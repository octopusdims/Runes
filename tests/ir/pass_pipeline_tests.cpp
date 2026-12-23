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
    function.parameters.push_back({.name = "output",
                                   .kind = ParameterKind::buffer,
                                   .element_type = type_of<std::uint32_t>(),
                                   .access = ResourceAccess::write});
    for (ir::NodeId id = 0; id < 20; ++id) {
        function.nodes.push_back({.id = id, .kind = ir::NodeKind::constant, .type = type_of<std::uint32_t>()});
        function.blocks[0].statements.push_back({.kind = ir::StatementKind::buffer_write,
                                                 .operands = {id, id, ir::invalid_node, ir::invalid_node}});
    }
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
    check(pipeline.fixed_point(passes, 4).has_value(), "valid fixed-point pipeline was rejected");
    check(diagnostics.iterations == 4 && diagnostics.exit_reason == ir::PipelineExitReason::iteration_limit,
          "changing pipeline did not stop at four iterations");
    check(diagnostics.optimization_passes.size() == 8, "pipeline omitted a pass after an earlier change");
    for (std::size_t i = 0; i < 8; ++i) {
        const auto &pass = diagnostics.optimization_passes[i];
        check(pass.name == (i % 2 ? "observe" : "grow") && pass.iteration == i / 2,
              "pipeline changed pass order or iteration numbering");
        check(pass.changed == (i % 2 == 0) && pass.elapsed_ms >= 0, "pass change or timing report is invalid");
        check(pass.specialization_nodes_added == (i % 2 == 0 ? 1u : 0u),
              "growth budget counter leaked across pass boundaries");
    }
    context.statistics.specialization_nodes_added = 10;
    context.work.remaining = ir::detail::SpecializationWorkBudget::default_limit - 10;
    check(pipeline.fixed_point(passes, 4).has_value(), "budget fallback invalidated the pipeline");
    const auto &exhausted = diagnostics.optimization_passes[8];
    check(exhausted.budget_exhausted && exhausted.exit_reason == ir::PassExitReason::budget_exhausted &&
              diagnostics.exit_reason == ir::PipelineExitReason::converged && diagnostics.iterations == 1,
          "budget fallback failed to converge or lost its exit reason");
}
void redundant_cleanup() {
    ir::Function f;
    f.blocks.push_back({.id = 0});
    ir::OptimizationDiagnostics d;
    ir::detail::PassContext context{f, d.optimizations, {}};
    ir::detail::PassPipeline pipeline{context, d};
    const ir::detail::Pass cleanup{"cleanup", ir::detail::cleanup};
    check(pipeline.run(cleanup, 0).has_value() && pipeline.run(cleanup, 1).has_value() &&
              d.optimization_passes.back().exit_reason == ir::PassExitReason::reused,
          "converged cleanup reprocessed unchanged IR");
    check(pipeline.run({"add-unused", [](ir::detail::PassContext &ctx) -> ir::detail::PassResult {
              ctx.function.nodes.push_back({.id = 0, .kind = ir::NodeKind::constant, .type = type_of<bool>()});
              return {.changed = true};
          }}, 1).has_value(), "failed to mutate cleanup input");
    auto rerun = pipeline.run(cleanup, 2);
    check(rerun && *rerun && f.nodes.empty() && d.optimization_passes.back().node_delta == -1,
          "cleanup reused a stale result after IR mutation");
}
void analysis_invalidation() {
    ir::Function function;
    function.nodes.push_back({.id = 0, .kind = ir::NodeKind::constant, .type = type_of<bool>(), .immediate = {1u}});
    function.blocks = {{.id = 0, .statements = {{.kind = ir::StatementKind::if_,
                                               .operands = {0, ir::invalid_node, ir::invalid_node, ir::invalid_node},
                                               .body = 1}}},
                       {.id = 1}};
    ir::OptimizationDiagnostics diagnostics;
    ir::detail::PassContext context{function, diagnostics.optimizations, {}};
    ir::detail::PassPipeline pipeline{context, diagnostics};
    check(context.analyses.reachable_blocks(function)[1], "initial analysis missed a child block");
    const auto detached = pipeline.run({"detach",
                                        [](ir::detail::PassContext &ctx) -> ir::detail::PassResult {
                                            ctx.function.blocks[0].statements.clear();
                                            return {.changed = true};
                                        }},
                                       0);
    check(detached && *detached, "detach pass did not complete");
    const auto &pass = diagnostics.optimization_passes.back();
    check(pass.statement_delta == -1 && pass.node_delta == 0 &&
              ir::dump_diagnostics(pass).find("statement_delta=-1") != std::string::npos,
          "shrinking pass did not report a signed delta");
    check(!context.analyses.reachable_blocks(function)[1], "changed pass retained a stale reachability cache");
    ir::detail::PassContext independent{function, diagnostics.optimizations, {}};
    check(!independent.analyses.reachable_blocks(function)[1], "analysis leaked across preparation contexts");
    const auto growth = pipeline.run({"append",
                                      [](ir::detail::PassContext &ctx) -> ir::detail::PassResult {
                                          auto &nodes = ctx.function.nodes;
                                          nodes.push_back({.id = static_cast<ir::NodeId>(nodes.size()),
                                                           .kind = ir::NodeKind::constant, .type = type_of<bool>()});
                                          return {.changed = true};
                                      }}, 1);
    const auto &appended = diagnostics.optimization_passes.back();
    check(growth && *growth && appended.node_delta == 1 && appended.statement_delta == 0 &&
              appended.before.statements == 0 && appended.after.nodes == 2,
          "metrics were stale or a growing pass did not report its delta");
}

#ifndef NDEBUG
void invalid_stage_diagnostics() {
    ir::Function function;
    function.name = "pass_diagnostic_probe";
    function.blocks.push_back({.id = 0});
    ir::OptimizationDiagnostics diagnostics;
    ir::detail::PassContext context{function, diagnostics.optimizations, {}};
    ir::detail::PassPipeline pipeline{context, diagnostics};
    const auto rejected = pipeline.run({"invalidate-entry",
                                        [](ir::detail::PassContext &ctx) -> ir::detail::PassResult {
                                            ctx.function.entry_block = ir::invalid_block;
                                            return {.changed = true};
                                        }},
                                       2);
    check(!rejected && rejected.error().code == ErrorCode::invalid_program &&
              rejected.error().message.find("invalidate-entry (iteration 2)") != std::string::npos &&
              rejected.error().generated_source.find("pass_diagnostic_probe") != std::string::npos,
          "debug pass validation omitted the failing stage, iteration or IR dump");
}
#endif
} // namespace
int main() {
    try {
        fixed_point_budget();
        redundant_cleanup();
        analysis_invalidation();
#ifndef NDEBUG
        invalid_stage_diagnostics();
#endif
        std::cout << "pass sequencing, budgets and analysis invalidation passed\n";
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
