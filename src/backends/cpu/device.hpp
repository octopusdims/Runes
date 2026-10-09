#pragma once
#include <runes/cpu/options.hpp>
#include <runes/runtime/rhi/device_interface.hpp>
namespace runes::cpu::internal {
std::shared_ptr<detail::DeviceImpl> make_device(CpuOptions);
}
