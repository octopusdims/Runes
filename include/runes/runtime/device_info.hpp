#pragma once
#include <cstdint>
#include <cstddef>

namespace runes {
using DeviceId = std::uint64_t;

struct TextureTableFeatures {
    bool supported{}, enabled{};
    std::uint32_t max_count{};
};
struct DeviceCapabilities {
    std::uint32_t max_threadgroup_size_x{1024};
    std::uint32_t max_threadgroup_size_y{1024};
    std::uint32_t max_threadgroup_size_z{64};
    std::uint32_t max_threads_per_threadgroup{1024};
    std::size_t max_shared_memory_bytes{32768};
    bool non_uniform_threadgroups{true};
    bool native_graphics{false};
    bool presentation{false};
    bool gpu_timing{false};
    bool ray_tracing{false};
    TextureTableFeatures texture_tables{};
};

} // namespace runes
