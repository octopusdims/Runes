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
};
struct PreparationDiagnostics {
    bool optimization_enabled{};
    StageMetrics recorded, expanded, optimized;
    // Frontend definition invocation; separate from validation and expansion.
    double recording_ms{}, record_validation_ms{}, expansion_ms{}, expanded_validation_ms{};
    double finalization_validation_ms{};
    double optimization_ms{}, optimized_validation_ms{};
    OptimizationStatistics optimizations;
    std::vector<ExpansionContribution> expansion_sources;
};
// Backend-local storage decisions, separate from logical IR private arrays.
struct LocalStorageDiagnostics {
    bool supported{}, enabled{}, control_flow_fallback{};
    std::size_t eligible{}, lowered{}, retained{}, mutable_locals{}, function_variables{};
};
struct CompilationDiagnostics {
    PreparationDiagnostics preparation;
    // Inclusive compile_impl wall time: backend codegen, driver compilation,
    // pipeline specialization and cache lookup. It is not shader-only timing.
    double backend_lowering_ms{};
    // Per-request Vulkan compute stages; null means not reported/executed.
    // Codegen includes IR validation, assembly, SPIR-V validation and text.
    std::optional<double> spirv_codegen_and_validation_ms;
    // Inclusive synchronous vkCreateComputePipelines wall time, not a
    // driver-internal compiler-only metric. No timer is reused on cache hits.
    std::optional<double> native_pipeline_creation_ms;
    // Runes's in-process threadgroup variant lookup; not a driver cache hit.
    std::optional<bool> specialization_cache_hit;
    // CPU LLVM stages. Optimization is absent when a verified native object
    // is reused; object lookup includes checksum validation and cached IR text.
    std::optional<double> llvm_lowering_ms, llvm_optimization_ms, native_codegen_and_link_ms;
    std::optional<double> cpu_object_cache_lookup_ms;
    std::optional<bool> cpu_object_cache_hit;
    // Selected packet width and effective width after scalar fallback.
    std::optional<unsigned> cpu_selected_vector_width, cpu_effective_vector_width;
    bool backend_cache_hit{};
    // True for backends that report an in-process pipeline cache lookup.
    bool backend_cache_lookup{};
    LocalStorageDiagnostics local_storage;
};
struct OptimizationOptions {
    bool enabled{true};
};
struct PreparedFunction {
    std::shared_ptr<const Function> function;
    PreparationDiagnostics diagnostics;
};

[[nodiscard]] StageMetrics measure(const Function &function);
// Validates before optimization, then validates the resulting ordinary IR.
// Reachable resource/atomic/trace operations are never moved or duplicated;
// proven-unreachable branches and unreferenced private allocations may be
// removed. Live allocation extents and floating-point expression order remain.
// Private IDs are remapped together with reads, writes and tile outputs.
[[nodiscard]] std::expected<PreparedFunction, Error> prepare_function(std::shared_ptr<const Function> function,
                                                                      OptimizationOptions options = {});
[[nodiscard]] std::string dump_diagnostics(const PreparationDiagnostics &diagnostics);
[[nodiscard]] std::uint64_t preparation_cache_hash(const Function &function, bool optimize_ir, bool fast_math);

} // namespace runes::ir
