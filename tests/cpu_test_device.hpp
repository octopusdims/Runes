#pragma once
#include <runes/backends/cpu.hpp>
#include "../src/backends/cpu/device.hpp"

namespace runes::tests {
inline std::expected<Device, Error> create_cpu_device(cpu::CpuOptions options, unsigned width) {
    if (width == 0) return cpu::create_device(std::move(options));
    try {
        return Device{cpu::internal::make_device(std::move(options), width)};
    } catch (const std::exception &error) {
        return std::unexpected(Error{.code = ErrorCode::backend_unavailable, .message = error.what()});
    }
}
} // namespace runes::tests
