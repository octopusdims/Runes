#pragma once

#include <cstddef>
#include <cstdint>

namespace runes {

struct CooperativeMatmulDesc {
    std::uint32_t m{}, n{}, k{};
};
enum class CooperativeMatmulBackend : std::uint8_t { metal_simdgroup, vulkan_cooperative, metal_tensor };
struct CooperativeMatmulSelection {
    CooperativeMatmulBackend backend{};
    std::uint32_t tile_m{}, tile_n{}, tile_k{}, subgroup_size{};
    std::size_t dispatch_count{1}, staging_allocations{}, staging_bytes{};
};

} // namespace runes
