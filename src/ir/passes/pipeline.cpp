#include <runes/ir/passes/aggregate.hpp>
#include <runes/ir/passes/pipeline.hpp>
#include "pass.hpp"
#include "epoch_memo.hpp"
#include "prepare.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <functional>
#include <limits>
#include <sstream>

namespace runes::ir {
namespace {
using Clock = std::chrono::steady_clock;
double milliseconds(Clock::time_point begin) {
    return std::chrono::duration<double, std::milli>(Clock::now() - begin).count();
}
} // namespace

StageMetrics measure(const Function &f) {
    StageMetrics result{.functions = 1 + f.module.functions.size(),
                        .nodes = f.nodes.size(),
                        .blocks = f.blocks.size(),
                        .parameters = f.parameters.size(),
                        .private_allocations = f.private_allocations.size(),
                        .shared_allocations = f.shared_allocations.size()};
    for (const auto &n : f.nodes)
        if (n.kind == NodeKind::local) ++result.locals;
    for (const auto &b : f.blocks) result.statements += b.statements.size();
    for (const auto &a : f.private_allocations) result.private_bytes += a.element_type.size_bytes() * a.count;
    for (const auto &a : f.shared_allocations) result.shared_bytes += a.element_type.size_bytes() * a.count;
    return result;
}
std::expected<PreparedFunction, Error> prepare_function(std::shared_ptr<const Function> f,
                                                        OptimizationOptions options) {
    if (!f)
        return std::unexpected(
            Error{.code = ErrorCode::invalid_program, .message = "IR preparation requires a function"});
    const auto begin = Clock::now();
    if (auto valid = validate(*f); !valid) return std::unexpected(valid.error());
    const auto validation_ms = milliseconds(begin);
    const auto expanded = measure(*f);
    auto result = detail::prepare_validated_function(std::move(f), options, expanded);
    if (result) result->diagnostics.expanded_validation_ms = validation_ms;
    return result;
}

std::expected<PreparedFunction, Error> detail::prepare_validated_function(std::shared_ptr<const Function> f,
                                                                          OptimizationOptions options,
                                                                          StageMetrics expanded) try {
    PreparedFunction result;
    result.diagnostics.optimization_enabled = options.enabled;
    result.diagnostics.expanded = expanded;
    result.diagnostics.optimization_passes.reserve(options.enabled ? 11 : 1);
    const auto start = Clock::now();
    auto lowered = lower_aggregates(f);
    // An already flat input is returned by identity. Reuse the validated
    // metrics instead of rescanning the arena.
    OptimizationPassDiagnostics lowering{.name = "aggregate-lowering", .elapsed_ms = milliseconds(start),
                                          .before = expanded, .after = expanded};
    if (lowered != f) {
        lowering.changed = true;
        lowering.exit_reason = PassExitReason::changed;
        lowering.after = measure(*lowered);
        lowering.node_delta = static_cast<std::ptrdiff_t>(lowering.after.nodes) -
                              static_cast<std::ptrdiff_t>(expanded.nodes);
        lowering.statement_delta = static_cast<std::ptrdiff_t>(lowering.after.statements) -
                                   static_cast<std::ptrdiff_t>(expanded.statements);
        f = std::move(lowered);
    }
    const auto initial_metrics = lowering.after;
    const auto lowering_ms = lowering.elapsed_ms;
    result.diagnostics.optimization_passes.push_back(std::move(lowering));
#ifndef NDEBUG
    if (auto valid = detail::validate_stage(*f, "aggregate-lowering", 0); !valid)
        return std::unexpected(std::move(valid.error()));
#endif
    if (options.enabled) {
        auto begin = Clock::now();
        auto optimized = std::make_shared<Function>(*f);
        detail::PassContext context{*optimized, result.diagnostics.optimizations, options, initial_metrics};
        detail::PassPipeline pipeline{context, result.diagnostics};
        // Literal-only pruning precedes flow environments and FP preflight.
        if (auto initial = pipeline.run({"initial-constant-cfg-dce", detail::cleanup}, 0); !initial)
            return std::unexpected(std::move(initial.error()));
        std::array<detail::Pass, 5> iteration{};
        std::size_t pass_count{};
        if (!optimized->module.functions.empty())
            iteration[pass_count++] = {"forward-call-fields", detail::forward_call_fields,
                                       detail::PreservedAnalyses::reachability};
        iteration[pass_count++] = {"structured-dataflow", detail::structured_dataflow};
        if (options.eliminate_dead_private_writes)
            iteration[pass_count++] = {"private-store-dce", detail::private_store_dce,
                                      detail::PreservedAnalyses::reachability};
        if (options.reuse_region_expressions)
            iteration[pass_count++] = {"region-expression-reuse", detail::reuse_expressions,
                                      detail::PreservedAnalyses::reachability};
        iteration[pass_count++] = {"constant-cfg-dce", detail::cleanup};
        if (auto optimized_stages = pipeline.fixed_point(std::span{iteration.data(), pass_count}, 4); !optimized_stages)
            return std::unexpected(std::move(optimized_stages.error()));
        result.diagnostics.optimization_ms = lowering_ms + milliseconds(begin);
        begin = Clock::now();
        if (auto valid = validate(*optimized); !valid) {
            auto error = valid.error();
            error.generated_source = dump(*optimized);
            return std::unexpected(std::move(error));
        }
        result.diagnostics.optimized_validation_ms = milliseconds(begin);
        result.diagnostics.optimized = context.metrics;
        result.function = std::move(optimized);
    } else {
        result.function = std::move(f);
        result.diagnostics.optimized = initial_metrics;
    }
    return result;
} catch (const detail::MemoEpochExhausted &) {
    return std::unexpected(
        Error{.code = ErrorCode::compilation_failed, .message = "shared preparation memo epoch limit exceeded"});
}
std::string dump_diagnostics(const OptimizationPassDiagnostics &pass) {
    std::ostringstream out;
    out << "pass: " << pass.name << " iteration=" << pass.iteration << " milliseconds=" << pass.elapsed_ms
        << " nodes=" << pass.before.nodes << "->" << pass.after.nodes << " statements=" << pass.before.statements
        << "->" << pass.after.statements << " node_delta=" << pass.node_delta
        << " statement_delta=" << pass.statement_delta << " constants=" << pass.constants_folded
        << " copies=" << pass.copies_propagated << " branches=" << pass.branches_removed
        << " dead_nodes=" << pass.dead_nodes_removed << " dead_blocks=" << pass.dead_blocks_removed
        << " dead_statements=" << pass.dead_statements_removed << " reused=" << pass.expressions_reused
        << " private_forwarded=" << pass.private_reads_forwarded << " private_writes_removed=" << pass.private_writes_removed
        << " immutable_reused=" << pass.immutable_reads_reused << " regional_reused=" << pass.regional_expressions_reused
        << " table_components=" << pass.table_components_folded << " value_classes=" << pass.value_classes_specialized
        << " specialization_nodes_added=" << pass.specialization_nodes_added
        << " specialization_statements_added=" << pass.specialization_statements_added
        << " expression_nodes_added=" << pass.expression_nodes_added
        << " expression_statements_added=" << pass.expression_statements_added
        << " forwarded_call_fields=" << pass.forwarded_call_fields << " budget_fallbacks=" << pass.budget_fallbacks
        << " changed=" << pass.changed << " exit=" << to_string(pass.exit_reason) << '\n';
    return out.str();
}
std::string dump_diagnostics(const OptimizationDiagnostics &d) {
    std::ostringstream out;
    out << "IR preparation optimize=" << d.optimization_enabled << '\n';
    auto stage = [&](const char *name, const StageMetrics &m) {
        out << name << ": functions=" << m.functions << " nodes=" << m.nodes << " locals=" << m.locals
            << " blocks=" << m.blocks << " statements=" << m.statements << " parameters=" << m.parameters
            << " private=" << m.private_allocations << '/' << m.private_bytes << "B shared=" << m.shared_allocations
            << '/' << m.shared_bytes << "B\n";
    };
    stage("expanded", d.expanded);
    stage("optimized", d.optimized);
    out << "milliseconds: expanded_validate=" << d.expanded_validation_ms << " optimize=" << d.optimization_ms
        << " optimized_validate=" << d.optimized_validation_ms << '\n';
    out << "pipeline: iterations=" << d.iterations << " exit=" << to_string(d.exit_reason) << '\n';
    out << "optimizations: copy_candidates=" << d.optimizations.copy_candidates
        << " copies=" << d.optimizations.copies_propagated << " constants=" << d.optimizations.constants_folded
        << " branches=" << d.optimizations.branches_removed
        << " dead_statements=" << d.optimizations.dead_statements_removed
        << " dead_nodes=" << d.optimizations.dead_nodes_removed
        << " dead_blocks=" << d.optimizations.dead_blocks_removed << " reused=" << d.optimizations.expressions_reused
        << " table_components=" << d.optimizations.table_components_folded
        << " value_classes=" << d.optimizations.value_classes_specialized
        << " fact_bytes=" << d.optimizations.fact_bytes << " budget_fallbacks=" << d.optimizations.budget_fallbacks
        << " dataflow_iterations=" << d.optimizations.dataflow_iterations
        << " private_reads=" << d.optimizations.private_reads_forwarded
        << " private_writes_removed=" << d.optimizations.private_writes_removed
        << " region_expressions_reused=" << d.optimizations.regional_expressions_reused
        << " immutable_reads=" << d.optimizations.immutable_reads_reused << '\n';
    for (const auto &pass : d.optimization_passes) out << dump_diagnostics(pass);
    for (const auto &fallback : d.optimizations.fallbacks)
        out << "fallback: " << fallback.reason << " count=" << fallback.count << '\n';
    return out.str();
}
std::uint64_t preparation_cache_hash(const Function &f, bool optimize_ir, bool fast_math, std::uint64_t context) {
    auto hash = stable_hash(f);
    auto mix = [&](std::uint64_t value) { hash ^= value + 0x9e3779b97f4a7c15ull + (hash << 6u) + (hash >> 2u); };
    mix(optimize_ir);
    mix(fast_math);
    mix(context);
    return hash;
}
} // namespace runes::ir
