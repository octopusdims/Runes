#pragma once

#include "dsl_cost_report.hpp"
#include <runes/compiler.hpp>
#include <runes/backends/interpreter.hpp>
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
    unsigned warmups{3}, samples{30}, misses{7};
    bool smoke{false};
};

inline Device create_device(const std::string &backend) {
    if (backend == "interpreter") return interpreter::create_device();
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
    double construction_us{};
    std::function<Compiled(const Device &)> compile;
    std::function<Verification(const Device &)> verify;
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

template<typename Factory, typename Verify>
Fixture compute_fixture(Factory factory, Verify verify, double setup_us = 0) {
    return {[factory, verify] {
        const auto start = Clock::now();
        auto kernel = factory();
        auto entry = require(Kernel::create(kernel.recording()));
        const auto elapsed = microseconds(Clock::now() - start);
        if (kernel.build_error()) throw std::runtime_error{kernel.build_error()->describe()};
        Program program;
        program.construction_us = elapsed;
        program.recorded = {kernel.ast_ptr()};
        program.flat = {entry.ir_ptr()};
        program.capture_count = entry.captures().size();
        program.compile = [kernel](const Device &device) {
            const auto start = Clock::now();
            auto result = device.compile(kernel, {.fast_math = false});
            const auto elapsed = microseconds(Clock::now() - start);
            auto pipeline = require(std::move(result));
            return Compiled{std::make_shared<decltype(pipeline)>(std::move(pipeline)), elapsed};
        };
        program.verify = [kernel, verify](const Device &device) { return verify(device, kernel); };
        return program;
    }, setup_us};
}

template <typename Function> void count_function(const Function &f, Counts &c) {
    using NodeKind = decltype(f.nodes.front().kind);
    using StatementKind = decltype(f.blocks.front().statements.front().kind);
    ++c.functions;
    c.nodes += f.nodes.size(); c.blocks += f.blocks.size(); c.parameters += f.parameters.size();
    c.private_allocations += f.private_allocations.size(); c.shared_allocations += f.shared_allocations.size();
    for (const auto &node : f.nodes) c.locals += node.kind == NodeKind::local;
    for (const auto &block : f.blocks) {
        c.statements += block.statements.size();
        for (const auto &s : block.statements) {
            c.returns += s.kind == StatementKind::return_;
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
    for (const auto &source : program.recorded) result.push_back(require(compiler::prepare_entry({source})));
    return result;
}

inline std::vector<ir::ASTToIRResult> finalize(const Program &program) {
    std::vector<ir::ASTToIRResult> result;
    for (const auto &f : program.recorded) result.push_back(require(ir::lower_entry(f)));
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
void dispatch(const Device &device, const K &kernel, DispatchSize count, ThreadgroupSize group, A &&...arguments) {
    auto pipeline = require(device.compile(kernel));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(std::forward<A>(arguments)...), count, group));
    auto submission = require(device.submit(std::move(commands)));
    require(submission.wait());
}

} // namespace runes::bench
