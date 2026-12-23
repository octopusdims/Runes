#pragma once

#include "dsl_cost_report.hpp"
#include <runes/compiler.hpp>
#include <runes/backends/interpreter.hpp>
#ifdef RUNES_BENCH_CPU
#include <runes/backends/cpu.hpp>
#endif
#include <runes/codegen/msl.hpp>
#ifdef RUNES_BENCH_SPIRV
#include <runes/codegen/spirv.hpp>
#endif
#ifdef RUNES_BENCH_GRAPHICS
#include <runes/codegen/msl_graphics.hpp>
#include <runes/graphics.hpp>
#endif
#ifdef RUNES_BENCH_VULKAN
#include <runes/backends/vulkan.hpp>
#endif
#ifdef RUNES_BENCH_METAL
#include <runes/backends/metal.hpp>
#endif
#include <chrono>
#include <functional>
#include <unordered_set>

namespace runes::bench {
using Clock = std::chrono::steady_clock;
inline double microseconds(Clock::duration value) {
    return std::chrono::duration<double, std::micro>{value}.count();
}
template<typename T> T require(std::expected<T, Error> value) {
    if (!value) throw std::runtime_error{value.error().describe()};
    return std::move(*value);
}
inline void require(std::expected<void, Error> value) {
    if (!value) throw std::runtime_error{value.error().describe()};
}
inline void check(bool value, const char *message) { if (!value) throw std::runtime_error{message}; }

struct Options {
    std::string backend{"interpreter"}, output{"dsl-cost"}, filter, cpu{"unspecified"}, driver{"unreported"}, environment{"unreported"};
    unsigned warmups{3}, samples{30}, first_samples{7};
    bool smoke{false}, policy_batches{false}, trial_auto{false};
};

inline Device create_device(const std::string &backend) {
    if (backend == "interpreter") return interpreter::create_device();
#ifdef RUNES_BENCH_CPU
    if (backend == "cpu") return require(cpu::create_device());
#endif
#ifdef RUNES_BENCH_VULKAN
    if (backend == "vulkan") return require(vulkan::create_device());
#endif
#ifdef RUNES_BENCH_METAL
    if (backend == "metal") return require(metal::create_device());
#endif
    throw std::runtime_error{"requested backend was not built: " + backend};
}

struct Compiled {
    std::shared_ptr<void> keep_alive;
    double us{};
};

struct Program {
    std::vector<std::shared_ptr<const ast::Function>> recorded;
    std::vector<std::shared_ptr<const ir::Function>> flat;
    std::size_t capture_count{};
    std::optional<CallPolicy> policy;
    ir::AutoCallProfile auto_profile{ir::AutoCallProfile::inline_only};
    double construction_us{};
    std::function<Compiled(const Device &)> compile;
    std::function<Verification(const Device &)> verify;
    std::function<void(const Device &, const Options &, Result &)> measure_dispatch;
#ifdef RUNES_BENCH_GRAPHICS
    std::optional<graphics::VertexLayout> layout;
#endif
};

struct Fixture {
    std::function<Program()> construct;
    // For the explicitly pre-recorded Callable cases, setup is intentionally
    // outside repeated Kernel construction, but is still reported separately.
    double callable_setup_us{};
};

struct Workload {
    std::string name, variant, pair;
    unsigned size{}, depth{};
    std::function<Fixture(const Device &)> prepare;
};

template<typename Factory, typename Verify, typename Time = std::nullptr_t>
Fixture compute_fixture(Factory factory, Verify verify, double setup_us = 0,
                        std::optional<CallPolicy> policy = {}, Time time = nullptr) {
    return {[factory, verify, policy, time] {
        const auto start = Clock::now();
        auto kernel = factory();
        auto entry = require(Kernel::create(kernel.recording()));
        const auto elapsed = microseconds(Clock::now() - start);
        if (kernel.build_error()) throw std::runtime_error{kernel.build_error()->describe()};
        Program program;
        program.construction_us = elapsed;
        program.recorded = {kernel.ast_ptr()};
        program.policy = policy;
        // Generic inspection defaults to Inline, independent of Device::compile.
        // For policy comparisons also lower the offline codegen input with that policy.
        if (policy)
            program.flat = {require(ir::lower_entry(kernel.ast_ptr(), {.call_policy = *policy,
                .auto_profile = program.auto_profile})).function};
        else
            program.flat = {entry.ir_ptr()};
        program.capture_count = entry.captures().size();
        program.compile = [kernel, policy](const Device &device) {
            const auto start = Clock::now();
            auto result = device.compile(kernel, {.call_policy = policy.value_or(CallPolicy::Auto)});
            const auto elapsed = microseconds(Clock::now() - start);
            auto pipeline = require(std::move(result));
            return Compiled{std::make_shared<decltype(pipeline)>(std::move(pipeline)), elapsed};
        };
        program.verify = [kernel, verify](const Device &device) { return verify(device, kernel); };
        if constexpr (!std::same_as<Time, std::nullptr_t>) {
            if (policy) {
                program.measure_dispatch = [kernel, time, policy](const Device &d, const Options &o, Result &r) {
                    time(d, kernel, *policy, o, r);
                };
            }
        }
        return program;
    }, setup_us};
}

template <typename Function> void count_function(const Function &f, Counts &c) {
    using NodeKind = decltype(f.nodes.front().kind);
    using StatementKind = decltype(f.blocks.front().statements.front().kind);
    ++c.functions;
    if constexpr (std::same_as<Function, ir::Function>) {
        c.functions += f.module.functions.size();
        c.retained_functions += f.module.functions.size();
        for (const auto &fn : f.module.functions) c.parameters += fn.parameters.size();
    }
    c.nodes += f.nodes.size(); c.blocks += f.blocks.size(); c.parameters += f.parameters.size();
    c.private_allocations += f.private_allocations.size(); c.shared_allocations += f.shared_allocations.size();
    for (const auto &node : f.nodes) c.locals += node.kind == NodeKind::local;
    for (const auto &block : f.blocks) {
        c.statements += block.statements.size();
        for (const auto &s : block.statements) {
            c.returns += s.kind == StatementKind::return_;
            if constexpr (std::same_as<Function, ir::Function>) c.calls += s.kind == StatementKind::call;
            const bool declaration = s.kind == StatementKind::declare_local;
            const bool assignment = s.kind == StatementKind::assign_local;
            c.declarations += declaration; c.assignments += assignment;
            if ((declaration || assignment) && s.operands[1] != ir::invalid_node &&
                f.node(s.operands[1]).kind == NodeKind::local) {
                c.local_copy_initializers += declaration;
                c.local_copy_assignments += assignment;
            }
        }
    }
}

inline Counts count_source(const Program &program) {
    Counts result;
    std::unordered_set<const ast::Function *> seen;
    std::function<void(const ast::Function &)> visit = [&](const auto &f) {
        if (!seen.insert(&f).second) return;
        count_function(f, result);
        result.calls += f.calls.size();
        result.returns += f.returns.size();
        result.captures += f.captures.size();
        for (const auto &call : f.calls) visit(*call.callee);
    };
    for (const auto &f : program.recorded) visit(*f);
    return result;
}
inline Counts count_flat(const Program &program) {
    Counts result;
    for (const auto &f : program.flat) count_function(*f, result);
    result.captures = program.capture_count;
    return result;
}

inline std::vector<compiler::PreparedEntry> prepare(const Program &program) {
    std::vector<compiler::PreparedEntry> result;
    for (const auto &source : program.recorded)
        result.push_back(require(compiler::prepare_entry({.source = source,
            .call_policy = program.policy.value_or(CallPolicy::Inline), .auto_profile = program.auto_profile})));
    return result;
}

inline std::vector<ir::ASTToIRResult> finalize(const Program &program) {
    std::vector<ir::ASTToIRResult> result;
    for (const auto &f : program.recorded)
        result.push_back(require(ir::lower_entry(f, {.call_policy = program.policy.value_or(CallPolicy::Inline),
            .auto_profile = program.auto_profile})));
    return result;
}

inline std::string msl(const Program &program) {
#ifdef RUNES_BENCH_GRAPHICS
    if (program.layout) {
        return require(codegen::compile_graphics_msl(*program.flat[0], *program.flat[1], *program.layout)).source;
    }
#endif
    return require(codegen::compile_msl(*program.flat[0])).source;
}

#ifdef RUNES_BENCH_SPIRV
inline std::vector<codegen::SpirvArtifact> spirv(const Program &program) {
    codegen::SpirvOptions options{.fast_math = false};
#ifdef RUNES_BENCH_GRAPHICS
    if (program.layout) {
        require(graphics::validate_graphics_pipeline(*program.flat[0], *program.flat[1], *program.layout));
        options.vertex_stride = program.layout->stride();
        for (const auto &a : program.layout->attributes()) options.attributes.push_back({a.location, a.type, a.offset});
        std::map<unsigned, runes::Type> types;
        for (const auto &block : program.flat[0]->blocks) for (const auto &s : block.statements) {
            if (s.kind == ir::StatementKind::set_varying) types[s.index] = program.flat[0]->node(s.operands[0]).type;
        }
        unsigned location = 0;
        for (const auto &[logical, type] : types) {
            options.varyings.push_back({logical, location, type}); location += type.columns;
        }
    }
#endif
    std::vector<codegen::SpirvArtifact> result;
    for (const auto &f : program.flat) result.push_back(require(codegen::compile_spirv(*f, options)));
    return result;
}
#endif

inline bool equal_outputs(const std::vector<double> &a, const std::vector<double> &b) {
    if (a.size() != b.size()) return false;
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i]) ||
            std::abs(a[i] - b[i]) > 1e-5 * std::max(1.0, std::abs(b[i]))) return false;
    }
    return true;
}
inline Verification verified(std::vector<double> actual, std::vector<double> expected,
                             std::string method = "device execution against host reference") {
    auto passed = equal_outputs(actual, expected);
    if (!passed) throw std::runtime_error{"semantic verification failed: " + method};
    return {true, std::move(method), std::move(actual), std::move(expected)};
}

template<typename K, typename... A>
void dispatch(const Device &device, const K &kernel, CallPolicy policy, DispatchSize count, A &&...arguments) {
    auto pipeline = require(device.compile(kernel, {.call_policy = policy}));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(std::forward<A>(arguments)...), count));
    auto submission = require(device.submit(std::move(commands)));
    require(submission.wait());
}

template<typename K, typename... A>
void dispatch(const Device &device, const K &kernel, DispatchSize count, A &&...arguments) {
    dispatch(device, kernel, CallPolicy::Auto, count, std::forward<A>(arguments)...);
}

// Each call-policy fixture writes independent, contiguous records. Uploads,
// compilation, command encoding, profile retrieval and readback are untimed.
template<typename K, typename Input>
void measure_policy_dispatch(const Device &device, const K &kernel, CallPolicy policy,
                             const Options &options, Result &row, const Input &input) {
    row.items_per_dispatch = options.smoke ? 64u : options.backend == "interpreter" ? 128u : 4096u;
    row.dispatches_per_batch = options.smoke ? 2u : 4u;
    const auto &expected = row.verification.expected;
    auto output = device.create_buffer<float>(row.items_per_dispatch * expected.size());
    CompilationDiagnostics diagnostics;
    auto shader = require(device.compile(kernel, {.call_policy = policy, .diagnostics = &diagnostics,
        .experimental_auto_preserve = options.trial_auto && policy == CallPolicy::Auto}));
    row.artifact_bytes = diagnostics.artifact_bytes;
    count_function(*shader.prepared_ir(), row.runtime);
    Samples gpu;
    for (unsigned i = 0; i < options.warmups + options.samples; ++i) {
        CommandEncoder commands;
        for (unsigned j = 0; j < row.dispatches_per_batch; ++j)
            require(commands.dispatch(shader(input, output), row.items_per_dispatch));
        const auto start = Clock::now();
        auto submission = require(device.submit(std::move(commands)));
        require(submission.wait());
        const auto host_us = microseconds(Clock::now() - start);
        if (i < options.warmups) continue;
        row.timings["batch_submit_wait"].us.push_back(host_us);
        const auto profile = require(submission.profile());
        if (profile.gpu_ms && std::isfinite(*profile.gpu_ms) && *profile.gpu_ms >= 0)
            gpu.us.push_back(*profile.gpu_ms * 1000.);
    }
    if (gpu.us.size() == options.samples) row.timings["batch_gpu"] = std::move(gpu);
    const auto actual = require(output.download());
    for (unsigned lane = 0; lane < row.items_per_dispatch; ++lane) {
        for (std::size_t k = 0; k < expected.size(); ++k) {
            const auto reference = expected[k] + (k == 0 ? lane : 0u);
            check(actual[lane * expected.size() + k] == reference, "call policy batch differs from host reference");
        }
    }
}

} // namespace runes::bench
