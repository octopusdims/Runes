#include "vulkan_ray_device.hpp"
#include "vulkan_ray_build.hpp"
#include <limits>
namespace runes::vulkan::detail {
std::expected<std::shared_ptr<AS>, Error>
RayTracingDevice::create_mesh(const std::shared_ptr<rhi::BufferState> &vertices,
                              const std::shared_ptr<rhi::BufferState> &indices) {
    try {
        auto v = std::dynamic_pointer_cast<VulkanBuffer>(vertices);
        auto i = std::dynamic_pointer_cast<VulkanBuffer>(indices);
        if (!v || !i || v->device_id != _device->device_id() || i->device_id != _device->device_id())
            return std::unexpected(error("mesh buffers must belong to the ray tracing device", ErrorCode::invalid_binding));
        if (v->usage != BufferUsage::acceleration_build_input || i->usage != BufferUsage::acceleration_build_input)
            return std::unexpected(error("mesh buffers require acceleration_build_input usage", ErrorCode::invalid_binding));
        if (v->type != runes::type_of<float3>() || v->element_size != sizeof(float3) ||
            i->type != runes::type_of<std::uint32_t>() || i->element_size != sizeof(std::uint32_t) || v->count == 0 ||
            v->count > std::numeric_limits<std::uint32_t>::max() || i->count == 0 || i->count % 3 != 0 ||
            i->count / 3 > _device->native->acceleration_limits.maxPrimitiveCount ||
            i->count / 3 > std::numeric_limits<std::uint32_t>::max())
            return std::unexpected(error("mesh requires nonempty float3 vertices and flat u32 triangle indices within device limits",
                                         ErrorCode::invalid_binding));
        VkFormatProperties format{};
        _device->native->instance_api.vkGetPhysicalDeviceFormatProperties(_device->native->physical,
            VK_FORMAT_R32G32B32_SFLOAT, &format);
        if (!(format.bufferFeatures & VK_FORMAT_FEATURE_ACCELERATION_STRUCTURE_VERTEX_BUFFER_BIT_KHR))
            return std::unexpected(error("float3 acceleration vertices are unsupported", ErrorCode::unsupported));
        auto command = std::make_shared<BuildCommand>();
        command->target = std::make_shared<VulkanAccelerationStructure>();
        command->inputs = {v, i};
        command->geometry.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
        command->geometry.flags = VK_GEOMETRY_OPAQUE_BIT_KHR;
        auto &triangles = command->geometry.geometry.triangles;
        triangles.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR;
        triangles.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT;
        triangles.vertexData.deviceAddress = address(*v);
        triangles.vertexStride = sizeof(float3);
        triangles.maxVertex = static_cast<std::uint32_t>(v->count - 1);
        triangles.indexType = VK_INDEX_TYPE_UINT32;
        triangles.indexData.deviceAddress = address(*i);
        command->build.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
        command->range.primitiveCount = static_cast<std::uint32_t>(i->count / 3);
        return finish(std::move(command));
    } catch (const Failure &f) { return std::unexpected(f.error); }
      catch (const std::exception &e) { return std::unexpected(error(e.what())); }
}
} // namespace runes::vulkan::detail
