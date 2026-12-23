#include "pass.hpp"
#include "dataflow.hpp"
#include <chrono>

namespace runes::ir {
const char *to_string(PassExitReason reason) noexcept {
    switch (reason) {
    case PassExitReason::unchanged:
        return "unchanged";
    case PassExitReason::changed:
        return "changed";
    case PassExitReason::budget_exhausted:
        return "budget-exhausted";
    case PassExitReason::reused:
        return "reused";
    }
    return "unknown";
}
const char *to_string(PipelineExitReason reason) noexcept {
    switch (reason) {
    case PipelineExitReason::disabled:
        return "disabled";
    case PipelineExitReason::converged:
        return "converged";
    case PipelineExitReason::iteration_limit:
        return "iteration-limit";
    case PipelineExitReason::cache_hit:
        return "cache-hit";
    }
    return "unknown";
}
} // namespace runes::ir

namespace runes::ir::detail {
const std::vector<bool> &AnalysisCache::reachable_blocks(const Function &function) {
    if (!_reachable) _reachable = runes::detail::structurally_reachable_blocks(function);
    return *_reachable;
}
void AnalysisCache::invalidate(PreservedAnalyses preserved) {
    if (!(static_cast<unsigned>(preserved) & static_cast<unsigned>(PreservedAnalyses::reachability)))
        _reachable.reset();
}

PassContext::PassContext(Function &ir, OptimizationStatistics &stats, OptimizationOptions settings,
                         std::optional<StageMetrics> initial)
    : function{ir}, statistics{stats}, options{settings}, metrics{initial ? *initial : measure(function)} {
    const auto relative_budget = [&](std::size_t count) {
        const auto percentage = static_cast<std::uint64_t>(options.max_growth_percent);
        const auto limit = std::numeric_limits<std::size_t>::max();
        const auto whole = count / 100;
        const auto remainder = (count % 100) * percentage / 100;
        if (percentage && whole > (limit - remainder) / percentage) return limit;
        return static_cast<std::size_t>(whole * percentage + remainder);
    };
    node_budget = std::min(options.max_added_nodes, relative_budget(metrics.nodes));
    statement_budget = std::min(options.max_added_statements, relative_budget(metrics.statements));
}
OptimizationOptions PassContext::remaining_options() const {
    auto remaining = options;
    remaining.max_added_nodes = remaining_growth(node_budget, statistics.specialization_nodes_added);
    remaining.max_added_statements = remaining_growth(statement_budget, statistics.specialization_statements_added);
    remaining.max_added_nodes = remaining_growth(remaining.max_added_nodes, statistics.expression_nodes_added);
    remaining.max_added_statements =
        remaining_growth(remaining.max_added_statements, statistics.expression_statements_added);
    remaining.max_growth_percent = 100;
    return remaining;
}
void PassContext::fallback(const char *reason, bool budget) {
    record_fallback(statistics, reason, budget);
}

PassResult structured_dataflow(PassContext &context) {
    const auto before = context.statistics.budget_fallbacks;
    StructuredDataflow flow{context.function, context.statistics, context.remaining_options(),
                            context.retain_runtime_after_budget, &context.work};
    const auto changed = flow.run();
    context.retain_runtime_after_budget |= flow.exposure_budget_exhausted();
    return {changed, context.statistics.budget_fallbacks != before || context.work.exhausted};
}

#ifndef NDEBUG
std::expected<void, Error> validate_stage(const Function &function, const char *stage, unsigned iteration) {
    auto valid = validate(function);
    if (valid) return {};
    auto error = std::move(valid.error());
    error.message = "IR validation failed after " + std::string{stage} + " (iteration " +
                    std::to_string(iteration) + "). " + error.message;
    error.generated_source = dump(function);
    return std::unexpected(std::move(error));
}
#endif

std::expected<bool, Error> PassPipeline::run(Pass pass, unsigned iteration) {
    // Passes are the only mutators. Reuse the last measurement instead of
    // scanning the whole node and block arenas twice per pass.
    OptimizationPassDiagnostics report{.name = pass.name, .iteration = iteration, .before = _context.metrics};
    // Cleanup is deterministic and has no work budget. A previous no-op
    // proves another one only until the next mutation of this IR revision.
    if (pass.run == cleanup && _cleanup_converged) {
        report.after = report.before;
        report.exit_reason = PassExitReason::reused;
        _diagnostics.optimization_passes.push_back(std::move(report));
        return false;
    }
    const auto prior = _context.statistics;
    const auto started = std::chrono::steady_clock::now();
    const auto result = pass.run(_context);
    report.elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
#ifndef NDEBUG
    if (auto valid = validate_stage(_context.function, pass.name, iteration); !valid)
        return std::unexpected(std::move(valid.error()));
#endif
    report.after = _context.metrics = measure(_context.function);
    const auto delta = [](std::size_t after, std::size_t before) {
        return static_cast<std::ptrdiff_t>(after) - static_cast<std::ptrdiff_t>(before);
    };
    report.node_delta = delta(report.after.nodes, report.before.nodes);
    report.statement_delta = delta(report.after.statements, report.before.statements);
    if (result.changed || report.node_delta || report.statement_delta || report.after.blocks != report.before.blocks)
        _cleanup_converged = false;
    else if (pass.run == cleanup)
        _cleanup_converged = true;
    report.changed = result.changed;
    report.budget_exhausted = result.budget_exhausted;
    report.exit_reason = result.budget_exhausted ? PassExitReason::budget_exhausted
                         : result.changed        ? PassExitReason::changed
                                                 : PassExitReason::unchanged;
    const auto &current = _context.statistics;
    report.constants_folded = current.constants_folded - prior.constants_folded;
    report.branches_removed = current.branches_removed - prior.branches_removed;
    report.dead_nodes_removed = current.dead_nodes_removed - prior.dead_nodes_removed;
    report.dead_statements_removed = current.dead_statements_removed - prior.dead_statements_removed;
    report.expressions_reused = current.expressions_reused - prior.expressions_reused;
    report.private_reads_forwarded = current.private_reads_forwarded - prior.private_reads_forwarded;
    report.immutable_reads_reused = current.immutable_reads_reused - prior.immutable_reads_reused;
    report.private_writes_removed = current.private_writes_removed - prior.private_writes_removed;
    report.regional_expressions_reused = current.regional_expressions_reused - prior.regional_expressions_reused;
    report.copies_propagated = current.copies_propagated - prior.copies_propagated;
    report.dead_blocks_removed = current.dead_blocks_removed - prior.dead_blocks_removed;
    report.table_components_folded = current.table_components_folded - prior.table_components_folded;
    report.value_classes_specialized = current.value_classes_specialized - prior.value_classes_specialized;
    report.specialization_nodes_added = current.specialization_nodes_added - prior.specialization_nodes_added;
    report.specialization_statements_added = current.specialization_statements_added - prior.specialization_statements_added;
    report.expression_nodes_added = current.expression_nodes_added - prior.expression_nodes_added;
    report.expression_statements_added = current.expression_statements_added - prior.expression_statements_added;
    report.forwarded_call_fields = current.forwarded_call_fields - prior.forwarded_call_fields;
    report.budget_fallbacks = current.budget_fallbacks - prior.budget_fallbacks;
    _diagnostics.optimization_passes.push_back(std::move(report));
    if (result.changed) _context.analyses.invalidate(pass.preserved);
    return result.changed;
}
std::expected<void, Error> PassPipeline::fixed_point(std::span<const Pass> passes, unsigned max_iterations) {
    _diagnostics.exit_reason = PipelineExitReason::iteration_limit;
    for (unsigned iteration = 0; iteration < max_iterations; ++iteration) {
        bool changed = false;
        for (const auto pass : passes) {
            auto result = run(pass, iteration);
            if (!result) return std::unexpected(std::move(result.error()));
            changed |= *result;
        }
        _diagnostics.iterations = iteration + 1;
        if (!changed) {
            _diagnostics.exit_reason = PipelineExitReason::converged;
            break;
        }
    }
    return {};
}
} // namespace runes::ir::detail
