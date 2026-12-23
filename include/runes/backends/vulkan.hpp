#pragma once

#include <filesystem>
#include <runes/shader_cache.hpp>
#include <optional>
#include <string>
#include <utility>
#include <vector>
#include <runes/runtime.hpp>
#include <runes/runtime/profiling.hpp>

namespace runes::vulkan {

struct DeviceOptions {
    // Index in Vulkan physical-device enumeration order. Empty selects a suitable GPU.
    std::optional<std::uint32_t> device_index;
    bool validation{false};
    // Opt in to supported low-precision, subgroup-size and KHR cooperative
    // matrix device features. This does not enable any Runes IR lowering.
    bool enable_optional_compute_features{false};
    // Opt in to persisted compute binaries on VK_KHR_pipeline_binary devices.
    // Legacy path, used if shader_cache.directory is empty.
    std::filesystem::path pipeline_cache_directory;
    // Overrides the legacy directory when supplied.
    ShaderCacheOptions shader_cache;
    // Compute-only clients can avoid window-system discovery and swapchain enablement.
    bool enable_presentation{true};
};

using InitializationTimings = std::vector<std::pair<std::string, double>>;
// Non-overlapping host durations in milliseconds. Empty on other backends.
[[nodiscard]] InitializationTimings initialization_timings(const Device &device);
// Opt in with RUNES_KERNEL_PROFILE=1 and RUNES_VULKAN_PIPELINE_STATS=1.
// Returns driver-reported properties of live compute programs, when available.
[[nodiscard]] std::vector<ExecutableStatistic> executable_statistics(const Device &device);

[[nodiscard]] std::expected<Device, Error> create_device(DeviceOptions options = {});

} // namespace runes::vulkan
