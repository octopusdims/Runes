#include "metal_ray_device.hpp"

namespace runes::metal {

std::expected<std::shared_ptr<detail::DeviceExtension>, Error>
create_metal_raytracing_extension(const std::shared_ptr<detail::DeviceImpl> &device) {
    auto metal = std::dynamic_pointer_cast<MetalDevice>(device);
    if (@available(macOS 11.0, *)) {
        if (metal && [(__bridge id<MTLDevice>)metal->native_handle() supportsRaytracing]) {
            return std::make_shared<rt::RayTracingDevice>(std::move(metal));
        }
    }
    return std::unexpected(Error{.code = ErrorCode::unsupported,
                                 .message = "Metal ray queries are unavailable"});
}

} // namespace runes::metal
