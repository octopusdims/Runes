#pragma once

#include <runes/codegen/diagnostics.hpp>

#include <string>
#include <array>
#include <optional>
#include <vector>
#include <runes/ir.hpp>
#include <runes/ir/passes/pipeline.hpp>

namespace runes::codegen {

enum class SpirvResourceKind : std::uint8_t {
    storage_buffer,
    sampled_image,
    storage_image,
    sampler,
    acceleration_structure,
    value
};
struct SpirvBinding {
    // A value uses a word offset into the packed dispatch values instead of a descriptor.
    std::uint32_t binding{0};
    SpirvResourceKind kind{SpirvResourceKind::storage_buffer};
    runes::Type element_type;
    runes::ResourceAccess access{runes::ResourceAccess::read};
    // Logical host layout; backing storage buffers are padded to whole 32-bit words.
    std::size_t element_stride{0};
    std::size_t column_stride{0};
    bool byte_boolean{false};
    std::uint32_t texture_count{};
};
struct SpirvAttribute {
    std::uint32_t location{0};
    runes::Type type;
    std::size_t offset{0};
};
struct SpirvVarying {
    std::uint32_t logical_location{0};
    std::uint32_t location{0};
    runes::Type type;
};
struct SpirvOptions {
    bool fast_math{false};
    // Bind proven write-once initialized locals at their declaration point.
    bool immutable_locals{true};
    std::size_t vertex_stride{0};
    std::vector<SpirvAttribute> attributes;
    // The graphics linker supplies the same mapping to both stages.
    std::vector<SpirvVarying> varyings;
    struct TileMatmulMode {
        std::uint32_t m{}, n{}, k{}, subgroup_size{}, threadgroup_size{};
        std::size_t max_shared_bytes{};
    };
    std::optional<TileMatmulMode> native_tile_matmul;
    // Portable Vulkan minimum for offline generation. Zero forces metadata storage.
    std::uint32_t max_push_constant_bytes{128};
    // Offline callers get canonical disassembly. The runtime can keep the
    // original assembly and avoid a second trip through SPIRV-Tools.
    bool disassemble{true};
};
struct SpirvArtifact {
    runes::EntryKind entry{runes::EntryKind::compute};
    std::vector<std::uint32_t> words;
    std::string assembly;
    std::uint32_t descriptor_set{0};
    std::vector<SpirvBinding> parameters;
    std::uint32_t metadata_binding{0};
    std::optional<std::uint32_t> vertices_binding;
    std::array<std::uint32_t, 3> local_size_specialization_ids{0, 1, 2};
    codegen::LocalStorageDiagnostics local_storage;
    // StorageBuffer FP32 atomic add requires the corresponding device feature.
    bool uses_float_atomic_add{false};
    bool uses_tile_matmul{false};
    // Requires device support for FP32 signed zero/Inf/NaN preservation.
    bool uses_strict_float32{false};
    // Values share one push range or follow the size table in the metadata buffer.
    std::uint32_t value_words{};
    bool uses_push_constants{};
};

[[nodiscard]] std::expected<SpirvArtifact, Error> compile_spirv(const ir::Function &function,
                                                                const SpirvOptions &options = {});

} // namespace runes::codegen
