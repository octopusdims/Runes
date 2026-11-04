#pragma once

#include <runes/ir.hpp>
#include <optional>

namespace runes::ir {

struct StageMetrics {
    std::size_t functions{}, nodes{}, locals{}, blocks{}, statements{}, parameters{};
    std::size_t private_allocations{}, private_bytes{}, shared_allocations{}, shared_bytes{};
};
struct ExpansionContribution {
    std::string function;
    std::uint64_t recorded_hash{};
    // First invocation location; counters aggregate this recorded definition.
    SourceLocation call_site;
    std::size_t invocations{}, nodes{}, statements{}, private_allocations{};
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
    std::size_t specialization_nodes_added{}, specialization_statements_added{};
    struct Fallback {
        std::string reason;
        std::size_t count{};
    };
    std::vector<Fallback> fallbacks;
};
struct OptimizationPassDiagnostics {
    std::string name;
    unsigned iteration{};
    double elapsed_ms{};
    StageMetrics before, after;
    std::size_t constants_folded{}, branches_removed{}, dead_nodes_removed{}, dead_statements_removed{};
    std::size_t expressions_reused{}, private_reads_forwarded{}, immutable_reads_reused{};
};
struct PreparationDiagnostics {
    bool optimization_enabled{};
    StageMetrics recorded, expanded, optimized;
    // Frontend definition invocation; separate from validation and expansion.
    double recording_ms{}, record_validation_ms{}, expansion_ms{}, expanded_validation_ms{};
    // Validation of the newly expanded recorded graph, before prepare_function.
    double finalization_validation_ms{};
    double optimization_ms{}, optimized_validation_ms{};
    OptimizationStatistics optimizations;
    std::vector<OptimizationPassDiagnostics> optimization_passes;
    std::vector<ExpansionContribution> expansion_sources;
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
    PreparationDiagnostics diagnostics;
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
[[nodiscard]] std::string dump_diagnostics(const PreparationDiagnostics &diagnostics);
[[nodiscard]] std::uint64_t preparation_cache_hash(const Function &function, bool optimize_ir, bool fast_math,
                                                   std::uint64_t context = 0);

} // namespace runes::ir
