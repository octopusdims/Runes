#pragma once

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
};

[[nodiscard]] std::expected<Device, Error> create_device(DeviceOptions options = {});

} // namespace runes::vulkan
