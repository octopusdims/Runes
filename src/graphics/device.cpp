#include <runes/graphics/device.hpp>
#ifdef RUNES_GRAPHICS_METAL
#include <runes/metal.hpp>
#elif defined(RUNES_GRAPHICS_VULKAN)
#include <runes/vulkan.hpp>
#endif

namespace runes::graphics {

std::expected<Device, Error> create_device() {
#ifdef RUNES_GRAPHICS_METAL
    auto device = runes::metal::create_device();
#elif defined(RUNES_GRAPHICS_VULKAN)
    auto device = runes::vulkan::create_device();
#else
    return std::unexpected(Error{.code = ErrorCode::backend_unavailable,
                                 .message = "no graphics backend was built"});
#endif
#if defined(RUNES_GRAPHICS_METAL) || defined(RUNES_GRAPHICS_VULKAN)
    if (!device) { return std::unexpected(device.error()); }
    return create_device(*device);
#endif
}

} // namespace runes::graphics
