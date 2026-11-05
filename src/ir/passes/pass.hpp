#pragma once

#include "dataflow.hpp"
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
    std::size_t node_budget{}, statement_budget{};
    SpecializationWorkBudget work;
    bool retain_runtime_after_budget{};

    PassContext(Function &, OptimizationStatistics &, OptimizationOptions);
    [[nodiscard]] OptimizationOptions remaining_options() const;
    bool charge_work(std::size_t amount = 1);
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

  public:
    PassPipeline(PassContext &context, OptimizationDiagnostics &diagnostics)
        : _context{context}, _diagnostics{diagnostics} {}
    bool run(Pass, unsigned iteration);
    void fixed_point(std::span<const Pass>, unsigned max_iterations);
};

PassResult cleanup(PassContext &);
PassResult structured_dataflow(PassContext &);
PassResult private_store_dce(PassContext &);
PassResult reuse_expressions(PassContext &);
} // namespace runes::ir::detail
