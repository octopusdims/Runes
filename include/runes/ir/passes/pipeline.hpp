#pragma once

#include <runes/ir.hpp>
#include <cstddef>
#include <optional>

namespace runes::ir {

struct StageMetrics {
    std::size_t functions{}, nodes{}, locals{}, blocks{}, statements{}, parameters{};
    std::size_t private_allocations{}, private_bytes{}, shared_allocations{}, shared_bytes{};
};
struct OptimizationStatistics {
    // Initialized locals whose folded initializer is a constant or local,
    // counted before the no-write proof rejects unsafe propagation.
    std::size_t copy_candidates{};
    std::size_t constants_folded{}, copies_propagated{}, branches_removed{};
    std::size_t dead_statements_removed{}, dead_nodes_removed{}, dead_blocks_removed{};
    std::size_t expressions_reused{}, table_components_folded{}, value_classes_specialized{};
    std::size_t fact_bytes{}, budget_fallbacks{}, dataflow_iterations{};
    std::size_t private_reads_forwarded{}, immutable_reads_reused{};
    std::size_t private_writes_removed{}, regional_expressions_reused{};
    std::size_t specialization_nodes_added{}, specialization_statements_added{};
    std::size_t expression_nodes_added{}, expression_statements_added{};
    std::size_t forwarded_call_fields{};
    struct Fallback {
        std::string reason;
        std::size_t count{};
    };
    std::vector<Fallback> fallbacks;
};
enum class PassExitReason { unchanged, changed, budget_exhausted, reused };
enum class PipelineExitReason { disabled, converged, iteration_limit, cache_hit };
[[nodiscard]] const char *to_string(PassExitReason) noexcept;
[[nodiscard]] const char *to_string(PipelineExitReason) noexcept;
struct OptimizationPassDiagnostics {
    std::string name;
    unsigned iteration{};
    double elapsed_ms{};
    StageMetrics before, after;
    bool changed{}, budget_exhausted{};
    PassExitReason exit_reason{PassExitReason::unchanged};
    std::size_t constants_folded{}, branches_removed{}, dead_nodes_removed{}, dead_statements_removed{};
    std::size_t expressions_reused{}, private_reads_forwarded{}, immutable_reads_reused{};
    std::size_t private_writes_removed{}, regional_expressions_reused{};
    std::ptrdiff_t node_delta{}, statement_delta{};
    std::size_t copies_propagated{}, dead_blocks_removed{}, table_components_folded{}, value_classes_specialized{};
    std::size_t specialization_nodes_added{}, specialization_statements_added{};
    std::size_t expression_nodes_added{}, expression_statements_added{}, forwarded_call_fields{};
    std::size_t budget_fallbacks{};
};
struct OptimizationDiagnostics {
    bool optimization_enabled{};
    StageMetrics expanded, optimized;
    double expanded_validation_ms{}, optimization_ms{}, optimized_validation_ms{};
    OptimizationStatistics optimizations;
    std::vector<OptimizationPassDiagnostics> optimization_passes;
    unsigned iterations{};
    PipelineExitReason exit_reason{PipelineExitReason::disabled};
};
// Runtime supplies these facts only for storage that cannot be mutated. Words
// contain count rows of type.scalar_count() semantic lanes, without ABI padding.
// IR never reads a device allocation or depends on a Runtime resource type.
struct ImmutableBufferFacts {
    std::uint32_t parameter_index{};
    Type type{};
    std::size_t count{};
    std::vector<std::uint32_t> words;
};
struct OptimizationOptions {
    bool enabled{true};
    // Experimental: enable explicitly until real-render performance is qualified.
    bool eliminate_dead_private_writes{false};
    bool reuse_region_expressions{false};
    std::span<const ImmutableBufferFacts> immutable_buffers{};
    std::size_t immutable_fact_bytes{64 * 1024};
    // Per region: zero disables value-class bodies; the generic arm remains.
    std::size_t max_specializations_per_region{4};
    std::size_t max_added_nodes{32 * 1024};
    std::size_t max_added_statements{32 * 1024};
    unsigned max_growth_percent{50};
};
struct PreparedFunction {
    std::shared_ptr<const Function> function;
    OptimizationDiagnostics diagnostics;
};

[[nodiscard]] StageMetrics measure(const Function &function);
// Validates before optimization, then validates the resulting ordinary IR.
// Atomic, trace, and collective anchors retain their statement-time identity.
// Bounds/error effects are preserved. Small static loops may be unrolled and
// constant-index private storage promoted within the configured growth budget.
// Unreferenced private allocations may be removed; live allocation IDs are
// remapped consistently across reads, writes and tile outputs.
// Floating-point expression order is preserved.
[[nodiscard]] std::expected<PreparedFunction, Error> prepare_function(std::shared_ptr<const Function> function,
                                                                      OptimizationOptions options = {});
[[nodiscard]] std::string dump_diagnostics(const OptimizationDiagnostics &diagnostics);
[[nodiscard]] std::string dump_diagnostics(const OptimizationPassDiagnostics &pass);
[[nodiscard]] std::uint64_t preparation_cache_hash(const Function &function, bool optimize_ir, bool fast_math,
                                                   std::uint64_t context = 0);

} // namespace runes::ir
