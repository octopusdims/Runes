#pragma once

#include <cstdint>
#include <expected>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <runes/error.hpp>
#include <runes/runtime/rhi/device_extension.hpp>
#include <runes/runtime/rhi/device_info.hpp>

namespace runes {

class Device;

// Native API availability is not a promise that Runes can emit the instruction.
// Unknown (known == false) is distinct from an observed unsupported feature.
struct ComputeFeature {
    bool known{false};
    bool supported{false};
    bool enabled{false};
    bool lowered{false};
};

struct SubgroupFeatures {
    // Zero means unreported. In Metal, width belongs to an individual pipeline;
    // a device-level query deliberately does not substitute a hard-coded width.
    std::uint32_t default_size{}, min_size{}, max_size{};
    bool size_is_pipeline_specific{false};
    ComputeFeature basic, vote, ballot, shuffle, shuffle_relative;
    ComputeFeature arithmetic, clustered, quad;
    ComputeFeature size_control, full_subgroups, extended_types;
    // Runes operation contracts, deliberately separate from native families.
    // sum_f32 is active-lane FP32 addition with native reassociation; size is
    // hardware width, not active-lane count. These are compute-stage operations.
    ComputeFeature size_query, lane_id_query, sum_f32;
};

struct LowPrecisionFeatures {
    // Buffer interface storage and shader arithmetic have independent gates.
    ComputeFeature storage_buffer_16bit, uniform_buffer_16bit;
    ComputeFeature storage_buffer_8bit, uniform_buffer_8bit;
    ComputeFeature float16_arithmetic, int16_arithmetic, int8_arithmetic;
    // A bfloat16 type/conversion capability alone does not imply scalar
    // arithmetic, dot products or cooperative-matrix instructions.
    ComputeFeature bfloat16_type, bfloat16_dot_product, bfloat16_matrix;
};

struct AtomicFeatures {
    // Scalar FP32 device-buffer fetch-add only: relaxed per-location atomicity.
    // This does not promise threadgroup, image, FP16 or BF16 atomics.
    ComputeFeature buffer_f32_add;
};

enum class MatrixComponent : std::uint8_t {
    unknown,
    float16,
    float32,
    float64,
    sint8,
    uint8,
    sint16,
    uint16,
    sint32,
    uint32,
    sint64,
    uint64,
    bfloat16
};
enum class MatrixScope : std::uint8_t { unknown, subgroup, workgroup };

struct CooperativeMatrixMode {
    std::uint32_t m{}, n{}, k{};
    MatrixComponent a{}, b{}, accumulator{}, result{};
    MatrixScope scope{};
    bool saturating_accumulation{false};
    // Original API tokens preserve information for unrecognized future values.
    std::uint32_t native_a{}, native_b{}, native_accumulator{}, native_result{}, native_scope{};
};

struct CooperativeMatrixFeatures {
    ComputeFeature multiply_add;
    // Required separately by SPV_KHR_cooperative_matrix; unknown on non-Vulkan APIs.
    ComputeFeature vulkan_memory_model;
    bool compute_stage{false};
    // Only a successful native enumeration sets this flag. An empty, unknown
    // list on Metal does not mean that SIMD-group matrix operations are absent.
    bool modes_enumerated{false};
    std::vector<CooperativeMatrixMode> modes;
    std::string native_api;
    // Metal 4 inline tensor matmul, distinct from legacy SIMD-group matrices.
    // Availability still requires successful per-pipeline MSL compilation.
    ComputeFeature tensor_multiply_add;
};

struct ComputeFeatures {
    DeviceId device_id{};
    SubgroupFeatures subgroup;
    LowPrecisionFeatures precision;
    CooperativeMatrixFeatures cooperative_matrix;
    std::string query_notes;
    AtomicFeatures atomics;
};

// Returns unsupported for backends that do not implement this optional
// extension. The returned snapshot owns no native device or tensor resources.
[[nodiscard]] std::expected<ComputeFeatures, Error> query_compute_features(const Device &device);

namespace detail {
// Existing custom DeviceImpl classes need no new virtual member or override.
class ComputeFeaturesExtension final : public DeviceExtension {
  public:
    static constexpr std::string_view extension_name = "runes.compute_features";
    ComputeFeatures features;
    explicit ComputeFeaturesExtension(ComputeFeatures value) : features{std::move(value)} {}
};
} // namespace detail
} // namespace runes
