#pragma once
#include <runes/cpu/options.hpp>
#include <runes/runtime/rhi/device_interface.hpp>
namespace runes::cpu::internal {
// Width is validated by the public factory before constructing the device.
std::shared_ptr<detail::DeviceImpl> make_device(CpuOptions);
}
