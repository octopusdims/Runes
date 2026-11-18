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

PassContext::PassContext(Function &ir, OptimizationStatistics &stats, OptimizationOptions settings)
    : function{ir}, statistics{stats}, options{settings} {
    const auto initial = measure(function);
    const auto relative_budget = [&](std::size_t count) {
        const auto percentage = static_cast<std::uint64_t>(options.max_growth_percent);
        const auto limit = std::numeric_limits<std::size_t>::max();
        const auto whole = count / 100;
        const auto remainder = (count % 100) * percentage / 100;
        if (percentage && whole > (limit - remainder) / percentage) return limit;
        return static_cast<std::size_t>(whole * percentage + remainder);
    };
    node_budget = std::min(options.max_added_nodes, relative_budget(initial.nodes));
    statement_budget = std::min(options.max_added_statements, relative_budget(initial.statements));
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
    const auto prior = _context.statistics;
    OptimizationPassDiagnostics report{.name = pass.name, .iteration = iteration, .before = measure(_context.function)};
    const auto started = std::chrono::steady_clock::now();
    const auto result = pass.run(_context);
    report.elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
#ifndef NDEBUG
    if (auto valid = validate_stage(_context.function, pass.name, iteration); !valid)
        return std::unexpected(std::move(valid.error()));
#endif
    report.after = measure(_context.function);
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
