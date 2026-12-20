#pragma once

#include <filesystem>
#include <optional>
#include <runes/runtime.hpp>

namespace runes::vulkan {

struct DeviceOptions {
    // Index in Vulkan physical-device enumeration order. Empty selects a suitable GPU.
    std::optional<std::uint32_t> device_index;
    bool validation{false};
    // Opt in to supported low-precision, subgroup-size and KHR cooperative
    // matrix device features. This does not enable any Runes IR lowering.
    bool enable_optional_compute_features{false};
    // Opt in to persisted compute binaries on VK_KHR_pipeline_binary devices.
    // Use a private, trusted directory. An empty path disables disk access.
    std::filesystem::path pipeline_cache_directory;
};

[[nodiscard]] std::expected<Device, Error> create_device(DeviceOptions options = {});

} // namespace runes::vulkan
