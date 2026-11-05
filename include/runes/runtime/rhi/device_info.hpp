#pragma once

#include <runes/runtime/device_info.hpp>

#include <cstddef>
#include <cstdint>

namespace runes {

namespace rhi {
enum class BackendKind : std::uint8_t { interpreter, metal, vulkan, cpu, custom };
class DeviceImpl;
} // namespace rhi

} // namespace runes
