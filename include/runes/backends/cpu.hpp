#pragma once

#include <runes/backends/cpu_options.hpp>
#include <runes/runtime.hpp>

namespace runes::cpu {

[[nodiscard]] std::expected<Device, Error> create_device(CpuOptions options = {});

} // namespace runes::cpu
