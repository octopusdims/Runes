#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <string>

#include <runes/runtime/buffer.hpp>
#include <runes/error.hpp>

namespace runes {
class Device;
class CommandEncoder;
namespace detail {
class CooperativeMatmulImpl;
}

struct CooperativeMatmulDesc {
    std::uint32_t m{}, n{}, k{};
};
enum class CooperativeMatmulBackend : std::uint8_t { metal_simdgroup, vulkan_cooperative, metal_tensor };
struct CooperativeMatmulSelection {
    CooperativeMatmulBackend backend{};
    std::uint32_t tile_m{}, tile_n{}, tile_k{}, subgroup_size{};
    std::size_t dispatch_count{1}, staging_allocations{}, staging_bytes{};
};

// Prepared native FP16 x FP16 -> FP32 row-major multiplication. FP32 describes
// accumulator/result types, not a strict IEEE scalar evaluation sequence.
// Internal precision, FMA/reassociation and exceptional/subnormal behavior
// follow the native matrix API; bitwise scalar/SIMT parity is not promised.
// This optional operation is not a general fragment type in the scalar DSL.
class CooperativeMatmulPipeline {
    std::shared_ptr<detail::CooperativeMatmulImpl> _impl;

  public:
    CooperativeMatmulPipeline() = default;
    explicit CooperativeMatmulPipeline(std::shared_ptr<detail::CooperativeMatmulImpl> impl) : _impl{std::move(impl)} {}
    [[nodiscard]] bool valid() const noexcept { return bool(_impl); }
    [[nodiscard]] const CooperativeMatmulDesc &descriptor() const;
    [[nodiscard]] const CooperativeMatmulSelection &selection() const;
    [[nodiscard]] const std::string &generated_source() const;
    // Two IEEE FP16 values per u32, low half first. All matrices start at element
    // zero. Inputs may alias each other; output must have distinct storage.
    // Records exactly one retained extension command. No allocation of tensor
    // staging, upload, readback, submission or wait is hidden in this operation.
    [[nodiscard]] std::expected<void, Error> encode(CommandEncoder &encoder, const Buffer<std::uint32_t> &packed_a,
                                                    const Buffer<std::uint32_t> &packed_b,
                                                    const Buffer<float> &output) const;
};

// Positive dimensions must be divisible by one implemented, natively supported
// tile mode. Unsupported device/features/shapes return unsupported before any
// command is recorded. Prepared pipelines retain no input/output buffers.
[[nodiscard]] std::expected<CooperativeMatmulPipeline, Error>
prepare_cooperative_matmul(const Device &device, CooperativeMatmulDesc descriptor);
} // namespace runes
