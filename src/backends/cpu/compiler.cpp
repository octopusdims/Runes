#include "compiler.hpp"
#include "lowering.hpp"
#include <runes/ir/collective.hpp>
#include "object_cache.hpp"
#include <runes/cpu/options.hpp>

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

#include <cmath>
#include <cstring>
#include <mutex>
#include <stdexcept>

namespace runes::cpu::internal {
namespace {
std::string llvm_message(llvm::Error error) { return llvm::toString(std::move(error)); }

} // namespace

std::expected<NativeProgram, Error> compile(const ir::Function &source, CompileOptions options,
                                            const CpuOptions &cpu_options) {
    try {
        if (ir::has_subgroup_nodes(source))
            return std::unexpected(Error{.code = ErrorCode::unsupported,
                                         .message = "CPU JIT does not emulate native subgroup operations"});
#ifndef RUNES_BACKEND_RAYTRACING
        for (const auto &parameter : source.parameters)
            if (parameter.kind == ir::ParameterKind::acceleration_structure)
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
        const auto target_identity = detected->getCPU() + ":" + detected->getFeatures().getString();
        auto cache = std::make_shared<ObjectCache>(cpu_options);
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
        symbol("runes_cpu_sample_level", &sample_level);
#ifdef RUNES_BACKEND_RAYTRACING
        symbol("runes_cpu_trace_ray", &trace_ray);
#endif
        if (auto error = jit->getMainJITDylib().define(llvm::orc::absoluteSymbols(std::move(symbols))))
            throw std::runtime_error(llvm_message(std::move(error)));
        auto generator =
            llvm::orc::DynamicLibrarySearchGenerator::GetForCurrentProcess(jit->getDataLayout().getGlobalPrefix());
        if (generator)
            jit->getMainJITDylib().addGenerator(std::move(*generator));
        else
            llvm::consumeError(generator.takeError());
        auto context = std::make_unique<llvm::LLVMContext>();
        auto module = std::make_unique<llvm::Module>("runes-cpu", *context);
        module->setDataLayout(jit->getDataLayout());
        module->setTargetTriple(jit->getTargetTriple());
        const auto lowering = lower_function(source, *context, *module, options.fast_math);
#ifndef NDEBUG
        std::string invalid;
        llvm::raw_string_ostream errors(invalid);
        if (llvm::verifyModule(*module, &errors)) throw std::runtime_error("invalid CPU LLVM IR: " + invalid);
#endif
        std::string fingerprint;
        llvm::raw_string_ostream key(fingerprint);
        key << "opt=" << options.optimize_ir << ";O3;" << LLVM_VERSION_STRING << ';' << target_identity << ';'
            << options.fast_math << ';' << options.initial_threadgroup.x << ',' << options.initial_threadgroup.y << ','
            << options.initial_threadgroup.z << ';';
        module->print(key, nullptr);
        module->setModuleIdentifier(digest(fingerprint));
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
        NativeProgram result;
        result.local_words = lowering.local_words;
        result.private_words = lowering.private_words;
        result.shared_words = lowering.shared_words;
        result.resumable = lowering.resumable;
        result.continuation_word = lowering.continuation_word;
        llvm::raw_string_ostream output(result.generated_source);
        module->print(output, nullptr);
        if (auto error = jit->addIRModule(llvm::orc::ThreadSafeModule(std::move(module), std::move(context))))
            throw std::runtime_error(llvm_message(std::move(error)));
        for (unsigned i = 0; i < lowering.segment_count; ++i) {
            auto address = jit->lookup("runes_cpu_entry_" + std::to_string(i));
            if (!address) throw std::runtime_error(llvm_message(address.takeError()));
            result.segments.push_back(address->toPtr<Entry>());
        }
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

} // namespace runes::cpu::internal
