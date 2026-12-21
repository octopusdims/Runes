#pragma once

#include <expected>

#include <runes/runtime.hpp>
#include <runes/shader_cache.hpp>

namespace runes::metal {

struct DeviceOptions {
    ShaderCacheOptions shader_cache;
};

[[nodiscard]] std::expected<Device, Error> create_device(DeviceOptions options = {});

} // namespace runes::metal
