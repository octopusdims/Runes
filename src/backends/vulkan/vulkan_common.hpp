#pragma once

#ifndef VK_NO_PROTOTYPES
#define VK_NO_PROTOTYPES
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <volk.h>
#define VMA_NULLABLE
#define VMA_NOT_NULL
#include <vk_mem_alloc.h>
#ifdef DeviceCapabilities
#undef DeviceCapabilities
#endif
#ifdef Bool
#undef Bool
#endif
#include <runes/error.hpp>
#include <exception>

namespace runes::vulkan::detail {

struct Failure : std::exception {
    Error error;
    explicit Failure(Error e) : error{std::move(e)} {}
    const char *what() const noexcept override { return error.message.c_str(); }
};
inline Error error(std::string message, ErrorCode code = ErrorCode::execution_failed) {
    return {.code = code, .message = std::move(message)};
}
inline void check(VkResult result, const char *operation) {
    if (result != VK_SUCCESS)
        throw Failure{error(std::string{operation} + " failed (VkResult " + std::to_string(result) + ')')};
}


} // namespace runes::vulkan::detail
