#include "ir/passes/pass.hpp"
#include <iostream>
#include <stdexcept>

using namespace runes;
namespace {
void check(bool value, const char *message) {
    if (!value) throw std::runtime_error{message};
}
void fixed_point_budget() {
    ir::Function function;
    function.blocks.push_back({.id = 0});
    function.nodes.resize(20);
    function.blocks[0].statements.resize(20);
    ir::OptimizationDiagnostics diagnostics;
    ir::detail::PassContext context{function, diagnostics.optimizations, {.max_growth_percent = 50}};
    ir::detail::PassPipeline pipeline{context, diagnostics};
    const ir::detail::Pass passes[] = {
        {"grow",
         [](ir::detail::PassContext &ctx) -> ir::detail::PassResult {
             const auto remaining = ctx.remaining_options();
             if (!remaining.max_added_nodes) return {.budget_exhausted = true};
             ++ctx.statistics.specialization_nodes_added;
             --ctx.work.remaining;
             return {.changed = true};
         }},
        {"observe", [](ir::detail::PassContext &ctx) -> ir::detail::PassResult {
             check(ctx.remaining_options().max_added_nodes == 10 - ctx.statistics.specialization_nodes_added,
                   "fixed-point iteration replenished the shared growth budget");
             check(ctx.work.remaining ==
                       ir::detail::SpecializationWorkBudget::default_limit - ctx.statistics.specialization_nodes_added,
                   "fixed-point iteration replenished the shared work budget");
             return {};
         }}};
    pipeline.fixed_point(passes, 4);
    check(diagnostics.iterations == 4 && diagnostics.exit_reason == ir::PipelineExitReason::iteration_limit,
          "changing pipeline did not stop at four iterations");
    check(diagnostics.optimization_passes.size() == 8, "pipeline omitted a pass after an earlier change");
    for (std::size_t i = 0; i < 8; ++i) {
        const auto &pass = diagnostics.optimization_passes[i];
        check(pass.name == (i % 2 ? "observe" : "grow") && pass.iteration == i / 2,
              "pipeline changed pass order or iteration numbering");
        check(pass.changed == (i % 2 == 0) && pass.elapsed_ms >= 0, "pass change or timing report is invalid");
    }
    context.statistics.specialization_nodes_added = 10;
    context.work.remaining = ir::detail::SpecializationWorkBudget::default_limit - 10;
    pipeline.fixed_point(passes, 4);
    const auto &exhausted = diagnostics.optimization_passes[8];
    check(exhausted.budget_exhausted && exhausted.exit_reason == ir::PassExitReason::budget_exhausted &&
              diagnostics.exit_reason == ir::PipelineExitReason::converged && diagnostics.iterations == 1,
          "budget fallback failed to converge or lost its exit reason");
}
void analysis_invalidation() {
    ir::Function function;
    function.blocks = {{.id = 0, .statements = {{.body = 1}}}, {.id = 1}};
    ir::OptimizationDiagnostics diagnostics;
    ir::detail::PassContext context{function, diagnostics.optimizations, {}};
    ir::detail::PassPipeline pipeline{context, diagnostics};
    check(context.analyses.reachable_blocks(function)[1], "initial analysis missed a child block");
    pipeline.run({"detach",
                  [](ir::detail::PassContext &ctx) -> ir::detail::PassResult {
                      ctx.function.blocks[0].statements.clear();
                      return {.changed = true};
                  }},
                 0);
    check(!context.analyses.reachable_blocks(function)[1], "changed pass retained a stale reachability cache");
    ir::detail::PassContext independent{function, diagnostics.optimizations, {}};
    check(!independent.analyses.reachable_blocks(function)[1], "analysis leaked across preparation contexts");
}
} // namespace
int main() {
    try {
        fixed_point_budget();
        analysis_invalidation();
        std::cout << "pass sequencing, budgets and analysis invalidation passed\n";
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
