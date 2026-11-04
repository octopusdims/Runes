#pragma once
#include <runes/backends/interpreter.hpp>
#ifdef RUNES_TEST_CPU
#include <runes/backends/cpu.hpp>
#endif
#ifdef RUNES_TEST_METAL
#include <runes/backends/metal.hpp>
#endif
#ifdef RUNES_TEST_VULKAN
#include <runes/backends/vulkan.hpp>
#endif
#include <cstdlib>
#include <charconv>
#include <string_view>

namespace runes::tests {
inline std::expected<Device, Error> create_device(std::string_view backend) {
    if (backend == "--interpreter" || backend.empty())
        return interpreter::create_device();
#ifdef RUNES_TEST_CPU
    if (backend == "--cpu") return cpu::create_device({.worker_threads = 4});
#endif
#ifdef RUNES_TEST_METAL
    if (backend == "--metal")
        return metal::create_device();
#endif
#ifdef RUNES_TEST_VULKAN
    if (backend == "--vulkan") {
        vulkan::DeviceOptions options{.validation = std::getenv("RUNES_VULKAN_VALIDATION") != nullptr};
        if (const auto *requested = std::getenv("RUNES_VULKAN_DEVICE")) {
            const std::string_view value{requested};
            std::uint32_t index{};
            const auto parsed = std::from_chars(value.data(), value.data() + value.size(), index);
            if (parsed.ec != std::errc{} || parsed.ptr != value.data() + value.size())
                return std::unexpected(Error{.code = ErrorCode::invalid_binding,
                    .message = "RUNES_VULKAN_DEVICE must be an unsigned device index"});
            options.device_index = index;
        }
        return vulkan::create_device(options);
    }
#endif
    return std::unexpected(
        Error{.code = ErrorCode::backend_unavailable, .message = "requested backend was not built"});
}
} // namespace runes::tests
