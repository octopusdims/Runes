#pragma once
#include <runes/interpreter.hpp>
#ifdef RUNES_TEST_CPU
#include <runes/cpu.hpp>
#endif
#ifdef RUNES_TEST_METAL
#include <runes/metal.hpp>
#endif
#ifdef RUNES_TEST_VULKAN
#include <runes/vulkan.hpp>
#endif
#include <cstdlib>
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
    if (backend == "--vulkan")
        return vulkan::create_device({.validation = std::getenv("RUNES_VULKAN_VALIDATION") != nullptr});
#endif
    return std::unexpected(
        Error{.code = ErrorCode::backend_unavailable, .message = "requested backend was not built"});
}
} // namespace runes::tests
