#pragma once

#include "optimization_budget.hpp"
#include <optional>

namespace runes::ir::detail {

enum class PreservedAnalyses : unsigned { none = 0, reachability = 1 };

// A cache belongs to one preparation and to its current IR revision. Passes
// explicitly declare preservation; a changed pass invalidates everything else.
class AnalysisCache {
    std::optional<std::vector<bool>> _reachable;

  public:
    [[nodiscard]] const std::vector<bool> &reachable_blocks(const Function &function);
    void invalidate(PreservedAnalyses preserved = PreservedAnalyses::none);
};

struct PassResult {
    bool changed{};
    bool budget_exhausted{};
};

struct PassContext {
    Function &function;
    OptimizationStatistics &statistics;
    OptimizationOptions options;
    AnalysisCache analyses;
    StageMetrics metrics;
    std::size_t node_budget{}, statement_budget{};
    SpecializationWorkBudget work;
    bool retain_runtime_after_budget{};

    PassContext(Function &, OptimizationStatistics &, OptimizationOptions, std::optional<StageMetrics> = {});
    [[nodiscard]] OptimizationOptions remaining_options() const;
    void fallback(const char *reason, bool budget = true);
};

struct Pass {
    const char *name;
    PassResult (*run)(PassContext &);
    PreservedAnalyses preserved{PreservedAnalyses::none};
};

class PassPipeline {
    PassContext &_context;
    OptimizationDiagnostics &_diagnostics;
    bool _cleanup_converged{};

  public:
    PassPipeline(PassContext &context, OptimizationDiagnostics &diagnostics)
        : _context{context}, _diagnostics{diagnostics} {}
    [[nodiscard]] std::expected<bool, Error> run(Pass, unsigned iteration);
    [[nodiscard]] std::expected<void, Error> fixed_point(std::span<const Pass>, unsigned max_iterations);
};

#ifndef NDEBUG
[[nodiscard]] std::expected<void, Error> validate_stage(const Function &, const char *stage, unsigned iteration);
#endif

PassResult cleanup(PassContext &);
PassResult forward_call_fields(PassContext &);
PassResult structured_dataflow(PassContext &);
PassResult private_store_dce(PassContext &);
PassResult reuse_expressions(PassContext &);
} // namespace runes::ir::detail
