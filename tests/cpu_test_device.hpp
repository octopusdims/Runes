#pragma once
#include <runes/cpu.hpp>

namespace runes::tests {
inline std::expected<Device, Error> create_cpu_device(cpu::CpuOptions options, unsigned width) {
    options.vector_width = width;
    return cpu::create_device(std::move(options));
}
} // namespace runes::tests
