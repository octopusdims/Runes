#pragma once
#include <runes/backends/cpu_options.hpp>
#include <runes/runtime/rhi/device_interface.hpp>
namespace runes::cpu::internal {
// Width override is internal and used by backend conformance tests only.
std::shared_ptr<detail::DeviceImpl> make_device(CpuOptions, unsigned vector_width = 0);
}
