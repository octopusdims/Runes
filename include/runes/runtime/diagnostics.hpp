#pragma once
#include <runes/ir/translators/diagnostics.hpp>
#include <runes/codegen/diagnostics.hpp>
#include <runes/dsl/function.hpp>
#include <optional>

namespace runes {
struct PreparationDiagnostics {
    bool optimization_enabled{};
    ir::StageMetrics recorded, expanded, optimized;
    // Frontend definition invocation; separate from validation and expansion.
    double recording_ms{}, record_validation_ms{}, expansion_ms{}, expanded_validation_ms{};
    // Validation of the newly expanded recorded graph, before prepare_function.
    double finalization_validation_ms{};
    double optimization_ms{}, optimized_validation_ms{};
    ir::OptimizationStatistics optimizations;
    std::vector<ir::OptimizationPassDiagnostics> optimization_passes;
    std::vector<ir::ExpansionContribution> expansion_sources;
    std::vector<dsl::RecordingRegion> recording_regions;
    unsigned iterations{};
    ir::PipelineExitReason exit_reason{ir::PipelineExitReason::disabled};
    void merge(ir::TranslationDiagnostics);
    void merge(ir::OptimizationDiagnostics);
};
[[nodiscard]] std::string dump_diagnostics(const PreparationDiagnostics &);

struct CompilationDiagnostics {
    // Same specialization identifier as SubmissionProfile::kernels when profiling.
    std::string kernel_id;
    PreparationDiagnostics preparation;
    // Optional front-end program library, before recording or Device::compile.
    std::optional<bool> program_cache_hit;
    std::optional<double> program_cache_lookup_ms;
    // Raster requests report each stage independently; absent on compute requests.
    std::optional<PreparationDiagnostics> vertex_preparation, fragment_preparation;
    std::optional<double> graphics_codegen_ms;
    // Inclusive compile_impl wall time: backend codegen, driver compilation,
    // pipeline specialization and cache lookup. It is not shader-only timing.
    double backend_lowering_ms{};
    // SPIR-V binary, Metal source or LLVM JIT object size, according to backend.
    // No estimate of hardware register allocation is derived from IR locals.
    std::optional<std::size_t> artifact_bytes;
    // Per-request Vulkan compute stages; null means not reported/executed.
    // Codegen includes IR validation, assembly, SPIR-V validation and text.
    std::optional<double> spirv_codegen_and_validation_ms;
    // Intermediate disk artifacts are independent of native programs. An
    // absent result means no lookup ran. Lookup includes keying and decoding.
    std::optional<bool> optimized_ir_cache_hit, codegen_cache_hit;
    std::optional<double> optimized_ir_cache_lookup_ms, codegen_cache_lookup_ms;
    // Reusing MSL source still requires building a Metal library.
    std::optional<double> msl_codegen_ms, msl_library_compile_ms;
    // Actual state of the returned pipeline, not merely an environment request.
    std::optional<bool> metal_shader_validation;
    // Wall time in vkCreateComputePipelines or Metal pipeline creation
    // (including Metal archive I/O). Excludes MSL library compilation.
    std::optional<double> native_pipeline_creation_ms;
    // Runes's in-process threadgroup variant lookup; not a driver cache hit.
    std::optional<bool> specialization_cache_hit;
    // Vulkan pipeline binary or Metal archive lookup. Absent if no disk lookup ran.
    std::optional<bool> pipeline_binary_cache_hit;
    // CPU LLVM stages. Lowering and optimization are absent when a verified
    // native object is reused; lookup includes the semantic key and checksums.
    std::optional<double> llvm_lowering_ms, llvm_optimization_ms, native_codegen_and_link_ms;
    std::optional<double> cpu_object_cache_lookup_ms;
    std::optional<bool> cpu_object_cache_hit;
    // In-process JIT reuse, separate from the optional disk object cache.
    std::optional<bool> cpu_program_cache_hit;
    // Selected packet width and effective width after scalar fallback.
    std::optional<unsigned> cpu_selected_vector_width, cpu_effective_vector_width;
    // Same recorded entry and options on this device. A hit skips IR preparation.
    bool preparation_cache_hit{};
    bool backend_cache_hit{};
    // True for backends that report an in-process pipeline cache lookup.
    bool backend_cache_lookup{};
    codegen::LocalStorageDiagnostics local_storage;

    // Only count a complete executable as an L1 hit. A cached Vulkan shader
    // may still need a new threadgroup specialization and a disk lookup.
    [[nodiscard]] std::optional<bool> memory_cache_hit() const noexcept {
        if (cpu_program_cache_hit) return cpu_program_cache_hit;
        if (specialization_cache_hit) return specialization_cache_hit;
        if (backend_cache_lookup) return backend_cache_hit;
        return {};
    }
    [[nodiscard]] std::optional<bool> disk_cache_hit() const noexcept {
        return cpu_object_cache_hit ? cpu_object_cache_hit : pipeline_binary_cache_hit;
    }
};
} // namespace runes
