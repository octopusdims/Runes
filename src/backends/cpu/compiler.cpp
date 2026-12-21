#include "compiler.hpp"
#include "lowering.hpp"
#include "ir/uniformity.hpp"
#include "core/program_encoding.hpp"
#include <runes/ir/collective.hpp>
#include "object_cache.hpp"
#include <runes/backends/cpu_options.hpp>
#include <runes/runtime/diagnostics.hpp>

#include <llvm/Config/llvm-config.h>
#include <llvm/ExecutionEngine/Orc/CompileUtils.h>
#include <llvm/ExecutionEngine/Orc/ExecutionUtils.h>
#include <llvm/ExecutionEngine/Orc/LLJIT.h>
#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Verifier.h>
#include <llvm/Passes/PassBuilder.h>
#include <llvm/Support/TargetSelect.h>
#include <llvm/Support/raw_ostream.h>
#include <llvm/TargetParser/Host.h>

#include <algorithm>
#include <cmath>
#include <chrono>
#include <cstring>
#include <mutex>
#include <stdexcept>
#if defined(_WIN32) && defined(_M_X64)
extern "C" void __chkstk();
#endif

namespace runes::cpu::detail {
namespace {
std::string llvm_message(llvm::Error error) { return llvm::toString(std::move(error)); }

std::string cache_identity(const ir::Function &source, CompileOptions options, std::span<const FrozenBuffer> frozen,
                           unsigned width, std::string_view target, const llvm::orc::LLJIT &jit, std::uint64_t preparation_identity) {
    std::string bytes;
    const auto integer = [&](std::uint64_t value) {
        for (unsigned i = 0; i < 8; ++i) {
            bytes.push_back(static_cast<char>(value & 0xffu));
            value >>= 8;
        }
    };
    const auto text = [&](std::string_view value) {
        integer(value.size());
        bytes.append(value);
    };
    text("runes-cpu-abi=11;O3;codegen=3");
    text(LLVM_VERSION_STRING);
    text(target);
    text(jit.getTargetTriple().str());
    text(jit.getDataLayout().getStringRepresentation());
#ifdef NDEBUG
    integer(0);
#else
    integer(1);
#endif
    integer(width);
    integer(options.optimize_ir);
    integer(preparation_identity);
    integer(options.fast_math);
    runes::detail::encode_semantics(source, [&](std::uint8_t value) { bytes.push_back(static_cast<char>(value)); });
    integer(frozen.size());
    for (const auto &buffer : frozen) {
        const auto type = source.parameters.at(buffer.binding).element_type;
        integer(buffer.binding);
        integer(buffer.count);
        integer(buffer.stride);
        integer(buffer.bytes.size());
        // Match lowering's canonicalization: ABI padding is never shader data.
        if (!buffer.stride || buffer.count > buffer.bytes.size() / buffer.stride ||
            buffer.count * buffer.stride != buffer.bytes.size() || buffer.stride < type.size_bytes())
            throw std::invalid_argument("invalid frozen CPU buffer layout");
        for (std::uint64_t i = 0; i < buffer.count; ++i)
            for (std::size_t component = 0; component < type.scalar_count(); ++component) {
                const auto offset = i * buffer.stride + runes::component_layout(type, component).offset;
                bytes.append(reinterpret_cast<const char *>(buffer.bytes.data() + offset), sizeof(std::uint32_t));
            }
    }
    return digest(bytes);
}

} // namespace

std::expected<NativeProgram, Error> compile(const ir::Function &source, CompileOptions options,
                                            const CpuOptions &cpu_options, std::span<const FrozenBuffer> frozen,
                                            unsigned vector_width, std::uint64_t preparation_identity,
                                            std::shared_ptr<runes::detail::ShaderDiskCache> disk) {
    try {
        using Clock = std::chrono::steady_clock;
        const auto milliseconds = [](Clock::time_point start) {
            return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        };
        if (options.diagnostics) {
            options.diagnostics->cpu_selected_vector_width.reset();
            options.diagnostics->cpu_effective_vector_width.reset();
            options.diagnostics->llvm_lowering_ms.reset();
            options.diagnostics->llvm_optimization_ms.reset();
            options.diagnostics->native_codegen_and_link_ms.reset();
            options.diagnostics->cpu_object_cache_lookup_ms.reset();
            options.diagnostics->cpu_object_cache_hit.reset();
        }
        if (ir::has_subgroup_nodes(source))
            return std::unexpected(Error{.code = ErrorCode::unsupported,
                                         .message = "CPU JIT does not emulate native subgroup operations"});
#ifndef RUNES_BACKEND_RAYTRACING
        for (const auto &parameter : source.parameters)
            if (parameter.kind == runes::ParameterKind::acceleration_structure)
                return std::unexpected(Error{.code = ErrorCode::unsupported,
                                             .message = "CPU JIT does not support acceleration structures"});
#endif
        static std::once_flag initialized;
        std::call_once(initialized, [] {
            llvm::InitializeNativeTarget();
            llvm::InitializeNativeTargetAsmPrinter();
        });
        auto detected = llvm::orc::JITTargetMachineBuilder::detectHost();
        if (!detected) throw std::runtime_error(llvm_message(detected.takeError()));
        detected->setCodeGenOptLevel(llvm::CodeGenOptLevel::Aggressive);
        if (!vector_width) {
            const auto features = detected->getFeatures().getString();
            vector_width =
                features.find("+avx512f") != std::string::npos                                                 ? 16u
                : features.find("+avx2") != std::string::npos                                                  ? 8u
                : (features.find("+sse2") != std::string::npos || features.find("+neon") != std::string::npos) ? 4u
                                                                                                               : 1u;
        }
        if (vector_width != 1 && vector_width != 4 && vector_width != 8 && vector_width != 16)
            throw std::invalid_argument("CPU vector width must be 0, 1, 4, 8 or 16");
        bool has_barriers = false;
        for (const auto &block : source.blocks)
            for (const auto &statement : block.statements) has_barriers |= statement.kind == ir::StatementKind::barrier;
        // Array-heavy kernels currently inflate masked SSA and spill traffic;
        // keep the established scalar path until that lowering is profitable.
        const bool vectorized = vector_width > 1 && !has_barriers && source.private_allocations.empty() &&
                                source.shared_allocations.empty() && !ir::detail::requires_full_threadgroups(source);
        if (options.diagnostics) {
            options.diagnostics->cpu_selected_vector_width = vector_width;
            options.diagnostics->cpu_effective_vector_width = vectorized ? vector_width : 1u;
        }
        const auto selected_width = vector_width;
        if (!vectorized) vector_width = 1;
        if (vector_width == 1 && detected->getTargetTriple().isX86()) {
            detected->getFeatures().AddFeature("avx512f", false);
            detected->getFeatures().AddFeature("avx512vl", false);
        }
        const auto target_identity = detected->getCPU() + ":" + detected->getFeatures().getString();
        auto cache = std::make_shared<ObjectCache>(cpu_options, std::move(disk));
        auto created =
            llvm::orc::LLJITBuilder{}
                .setJITTargetMachineBuilder(*detected)
                .setCompileFunctionCreator(
                    [cache](llvm::orc::JITTargetMachineBuilder target)
                        -> llvm::Expected<std::unique_ptr<llvm::orc::IRCompileLayer::IRCompiler>> {
                        return std::make_unique<llvm::orc::ConcurrentIRCompiler>(std::move(target), cache.get());
                    })
                .create();
        if (!created) throw std::runtime_error(llvm_message(created.takeError()));
        auto jit = std::shared_ptr<llvm::orc::LLJIT>(std::move(*created));
        llvm::orc::MangleAndInterner mangle(jit->getExecutionSession(), jit->getDataLayout());
        llvm::orc::SymbolMap symbols;
        auto symbol = [&](const char *name, auto address) {
            symbols[mangle(name)] =
                llvm::orc::ExecutorSymbolDef{llvm::orc::ExecutorAddr::fromPtr(address),
                                             llvm::JITSymbolFlags::Exported | llvm::JITSymbolFlags::Callable};
        };
        symbol("sqrtf", &::sqrtf);
        symbol("sinf", &::sinf);
        symbol("cosf", &::cosf);
        symbol("floorf", &::floorf);
        symbol("atan2f", &::atan2f);
        symbol("acosf", &::acosf);
        symbol("expf", &::expf);
        symbol("powf", &::powf);
        symbol("exp2f", &::exp2f);
        symbol("log2f", &::log2f);
        symbol("fmaf", &::fmaf);
        symbol("memcpy", &std::memcpy);
        symbol("memmove", &std::memmove);
        symbol("memset", &std::memset);
#if defined(_WIN32) && defined(_M_X64)
        symbol("__chkstk", &::__chkstk);
#endif
        symbol("runes_cpu_sample_level", &sample_level);
#ifdef RUNES_BACKEND_RAYTRACING
        symbol("runes_cpu_trace_ray", &trace_ray);
        symbol("runes_cpu_trace_simd", &trace_simd);
#endif
        if (auto error = jit->getMainJITDylib().define(llvm::orc::absoluteSymbols(std::move(symbols))))
            throw std::runtime_error(llvm_message(std::move(error)));
        auto generator =
            llvm::orc::DynamicLibrarySearchGenerator::GetForCurrentProcess(jit->getDataLayout().getGlobalPrefix());
        if (generator)
            jit->getMainJITDylib().addGenerator(std::move(*generator));
        else
            llvm::consumeError(generator.takeError());
        const auto cache_start = Clock::now();
        const auto identity = !cache->enabled()
            ? std::string{"runes-cpu"}
            : cache_identity(source, options, frozen, vector_width, target_identity, *jit, preparation_identity);
        auto cached = cache->lookup(identity);
        if (cache->enabled() && options.diagnostics) {
            options.diagnostics->cpu_object_cache_lookup_ms = milliseconds(cache_start);
            options.diagnostics->cpu_object_cache_hit = cached.has_value();
        }
        std::unique_ptr<llvm::LLVMContext> context;
        std::unique_ptr<llvm::Module> module;
        LoweringResult lowering;
        if (cached) {
            lowering = cached->layout;
        } else {
            const auto lowering_start = Clock::now();
            context = std::make_unique<llvm::LLVMContext>();
            module = std::make_unique<llvm::Module>("runes-cpu", *context);
            module->setDataLayout(jit->getDataLayout());
            module->setTargetTriple(jit->getTargetTriple());
            lowering =
                lower_function(source, *context, *module, options.fast_math, {}, "runes_cpu_entry_", vector_width);
            if (!frozen.empty()) {
                const auto specialized = lower_function(source, *context, *module, options.fast_math, frozen,
                                                        "runes_cpu_specialized_", vector_width);
                lowering.local_words = std::max(lowering.local_words, specialized.local_words);
            }
#ifdef NDEBUG
            if (vectorized || !source.module.functions.empty())
#endif
            {
                std::string invalid;
                llvm::raw_string_ostream errors(invalid);
                if (llvm::verifyModule(*module, &errors)) throw std::runtime_error("invalid CPU LLVM IR: " + invalid);
            }
            module->setModuleIdentifier(identity);
            if (options.diagnostics) options.diagnostics->llvm_lowering_ms = milliseconds(lowering_start);
        }
        NativeProgram result;
        result.selected_width = selected_width;
        result.vector_width = vectorized ? vector_width : 1;
        result.local_words = lowering.local_words;
        result.private_words = lowering.private_words;
        result.shared_words = lowering.shared_words;
        result.resumable = lowering.resumable;
        result.continuation_word = lowering.continuation_word;
        if (!cached) {
            const auto optimization_start = Clock::now();
            llvm::LoopAnalysisManager loops;
            llvm::FunctionAnalysisManager functions;
            llvm::CGSCCAnalysisManager cgscc;
            llvm::ModuleAnalysisManager modules;
            auto target = detected->createTargetMachine();
            if (!target) throw std::runtime_error(llvm_message(target.takeError()));
            llvm::PassBuilder passes(target->get());
            passes.registerModuleAnalyses(modules);
            passes.registerCGSCCAnalyses(cgscc);
            passes.registerFunctionAnalyses(functions);
            passes.registerLoopAnalyses(loops);
            passes.crossRegisterProxies(loops, functions, cgscc, modules);
            auto pipeline = passes.buildPerModuleDefaultPipeline(llvm::OptimizationLevel::O3);
            pipeline.run(*module, modules);
            if (options.diagnostics) options.diagnostics->llvm_optimization_ms = milliseconds(optimization_start);
            llvm::raw_string_ostream output(result.generated_source);
            module->print(output, nullptr);
            cache->source(result.generated_source, lowering);
        } else {
            result.generated_source = std::move(cached->source);
        }
        if (cached) result.artifact_bytes = cached->object->getBufferSize();
        const auto native_start = Clock::now();
        auto error = cached ? jit->addObjectFile(std::move(cached->object))
                            : jit->addIRModule(llvm::orc::ThreadSafeModule(std::move(module), std::move(context)));
        if (error) throw std::runtime_error(llvm_message(std::move(error)));
        for (unsigned i = 0; i < lowering.segment_count; ++i) {
            auto address = jit->lookup("runes_cpu_entry_" + std::to_string(i));
            if (!address) throw std::runtime_error(llvm_message(address.takeError()));
            if (vectorized)
                result.vector_entry = address->toPtr<VectorEntry>();
            else
                result.segments.push_back(address->toPtr<Entry>());
            if (!frozen.empty()) {
                auto specialized = jit->lookup("runes_cpu_specialized_" + std::to_string(i));
                if (!specialized) throw std::runtime_error(llvm_message(specialized.takeError()));
                if (vectorized)
                    result.specialized_vector_entry = specialized->toPtr<VectorEntry>();
                else
                    result.specialized_segments.push_back(specialized->toPtr<Entry>());
            }
        }
        if (options.diagnostics) options.diagnostics->native_codegen_and_link_ms = milliseconds(native_start);
        if (!cached) result.artifact_bytes = cache->compiled_bytes.load(std::memory_order_relaxed);
        if (options.diagnostics) options.diagnostics->artifact_bytes = result.artifact_bytes;
        struct Executable {
            std::shared_ptr<ObjectCache> cache;
            std::shared_ptr<llvm::orc::LLJIT> jit;
        };
        result.executable = std::make_shared<Executable>(std::move(cache), std::move(jit));
        return result;
    } catch (const std::exception &error) {
        return std::unexpected(Error{.code = ErrorCode::compilation_failed, .message = error.what()});
    }
}

} // namespace runes::cpu::detail
