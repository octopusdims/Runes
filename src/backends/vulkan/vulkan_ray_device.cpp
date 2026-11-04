#include "vulkan_ray_device.hpp"

namespace runes::vulkan {

std::expected<std::shared_ptr<detail::DeviceExtension>, Error>
create_raytracing_extension(const std::shared_ptr<detail::DeviceImpl> &device) {
    auto vulkan = std::dynamic_pointer_cast<VulkanDevice>(device);
    if (!vulkan || !vulkan->native->ray_tracing)
        return std::unexpected(error("Vulkan hardware ray queries are unavailable", ErrorCode::unsupported));
    return std::make_shared<rt::RayTracingDevice>(std::move(vulkan));
}

} // namespace runes::vulkan
