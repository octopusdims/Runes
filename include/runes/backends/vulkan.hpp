#pragma once

#include <filesystem>
#include <runes/shader_cache.hpp>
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
    // Legacy path, used if shader_cache.directory is empty.
    std::filesystem::path pipeline_cache_directory;
    // Overrides the legacy directory when supplied.
    ShaderCacheOptions shader_cache;
};

[[nodiscard]] std::expected<Device, Error> create_device(DeviceOptions options = {});

} // namespace runes::vulkan
