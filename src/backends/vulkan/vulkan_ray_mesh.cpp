#include "vulkan_ray_device.hpp"
#include "vulkan_ray_build.hpp"
#include <limits>
#include <cstring>
#include "raytracing/curve_data.hpp"
namespace runes::vulkan::detail {
std::expected<std::shared_ptr<AS>, Error>
RayTracingDevice::create_mesh(const std::shared_ptr<rhi::BufferState> &vertices,
                              const std::shared_ptr<rhi::BufferState> &indices) {
    try {
        auto v = std::dynamic_pointer_cast<VulkanBuffer>(vertices);
        auto i = std::dynamic_pointer_cast<VulkanBuffer>(indices);
        if (!v || !i || v->device_id != _device->device_id() || i->device_id != _device->device_id())
            return std::unexpected(
                error("mesh buffers must belong to the ray tracing device", ErrorCode::invalid_binding));
        if (v->usage != BufferUsage::acceleration_build_input || i->usage != BufferUsage::acceleration_build_input)
            return std::unexpected(
                error("mesh buffers require acceleration_build_input usage", ErrorCode::invalid_binding));
        if (v->type != runes::type_of<float3>() || v->element_size != sizeof(float3) ||
            i->type != runes::type_of<std::uint32_t>() || i->element_size != sizeof(std::uint32_t) || v->count == 0 ||
            v->count > std::numeric_limits<std::uint32_t>::max() || i->count == 0 || i->count % 3 != 0 ||
            i->count / 3 > std::numeric_limits<std::uint32_t>::max())
            return std::unexpected(
                error("mesh requires nonempty float3 vertices and flat u32 triangle indices within device limits",
                      ErrorCode::invalid_binding));
        VkFormatProperties format{};
        _device->native->instance_api.vkGetPhysicalDeviceFormatProperties(_device->native->physical,
                                                                          VK_FORMAT_R32G32B32_SFLOAT, &format);
        if (!(format.bufferFeatures & VK_FORMAT_FEATURE_ACCELERATION_STRUCTURE_VERTEX_BUFFER_BIT_KHR))
            return std::unexpected(error("float3 acceleration vertices are unsupported", ErrorCode::unsupported));
        auto group = std::make_shared<VulkanAccelerationStructure>();
        group->owner = _device;
        group->device_id = _device->device_id();
        const auto limit =
            raytracing::detail::build_limit(_device->native->acceleration_limits.maxPrimitiveCount, _limits.primitives);
        if (!limit)
            return std::unexpected(error("device reports no acceleration primitive capacity", ErrorCode::unsupported));
        for (std::size_t first = 0; first < i->count / 3;) {
            const auto count = static_cast<std::uint32_t>(std::min<std::size_t>(limit, i->count / 3 - first));
            auto command = std::make_shared<BuildCommand>();
            command->target = std::make_shared<VulkanAccelerationStructure>();
            command->target->primitive_base = static_cast<std::uint32_t>(first);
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
            triangles.indexData.deviceAddress = address(*i) + first * 3 * sizeof(std::uint32_t);
            command->build.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
            command->range.primitiveCount = count;
            auto built = finish(std::move(command));
            if (!built)
                return std::unexpected(built.error());
            group->children.push_back(std::move(*built));
            first += count;
        }
        return group->children.size() == 1 ? group->children.front() : group;
    } catch (const Failure &f) {
        return std::unexpected(f.error);
    } catch (const std::exception &e) {
        return std::unexpected(error(e.what()));
    }
}
std::expected<std::shared_ptr<AS>, Error>
RayTracingDevice::create_bspline_curves(std::span<const float4> controls, std::span<const std::uint32_t> segments,
                                        std::span<const float3> normals) {
    try {
        if (auto valid = raytracing::detail::validate_curves(controls, segments, normals); !valid)
            return std::unexpected(valid.error());
        auto group = std::make_shared<VulkanAccelerationStructure>();
        group->owner = _device;
        group->device_id = _device->device_id();
        group->kind = AS::Kind::curves;
        const auto record_limit = std::numeric_limits<std::uint32_t>::max() / (normals.empty() ? 20u : 36u);
        const auto limit =
            std::min(record_limit, raytracing::detail::build_limit(
                                       _device->native->acceleration_limits.maxPrimitiveCount, _limits.primitives));
        if (!limit)
            return std::unexpected(error("device reports no acceleration primitive capacity", ErrorCode::unsupported));
        for (std::size_t first = 0; first < segments.size();) {
            const auto count = std::min<std::size_t>(limit, segments.size() - first);
            auto part =
                create_curve_part(controls, segments.subspan(first, count), normals, static_cast<std::uint32_t>(first));
            if (!part)
                return std::unexpected(part.error());
            group->children.push_back(std::move(*part));
            first += count;
        }
        return group->children.size() == 1 ? group->children.front() : group;
    } catch (const Failure &f) {
        return std::unexpected(f.error);
    } catch (const std::exception &e) {
        return std::unexpected(error(e.what()));
    }
}
std::expected<std::shared_ptr<AS>, Error> RayTracingDevice::create_curve_part(std::span<const float4> controls,
                                                                              std::span<const std::uint32_t> segments,
                                                                              std::span<const float3> normals,
                                                                              std::uint32_t primitive_base) {
    try {
        const auto stride = (normals.empty() ? 5u : 9u) * sizeof(float4);
        auto boxes = allocate_buffer(_device->native, segments.size() * sizeof(VkAabbPositionsKHR), true,
                                     VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR |
                                         VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT);
        auto records =
            allocate_buffer(_device->native, segments.size() * stride, true, VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT);
        boxes->owner = _device;
        boxes->device_id = _device->device_id();
        records->owner = _device;
        records->device_id = _device->device_id();
        auto *bounds = static_cast<VkAabbPositionsKHR *>(boxes->mapped);
        auto *data = static_cast<std::byte *>(records->mapped);
        for (std::size_t index = 0; index != segments.size(); ++index) {
            const auto first = segments[index];
            const auto prepared = raytracing::detail::prepare_curve_span(
                std::span<const float4, 4>{controls.data() + first, 4},
                normals.empty() ? std::span<const float3>{} : normals.subspan(first, 4));
            if (!prepared)
                return std::unexpected(prepared.error());
            bounds[index] = {prepared->lower[0], prepared->lower[1], prepared->lower[2],
                             prepared->upper[0], prepared->upper[1], prepared->upper[2]};
            const float4 header{normals.empty() ? 0.f : 1.f, 0.f, 0.f, 0.f};
            std::memcpy(data + index * stride, &header, sizeof(header));
            std::memcpy(data + index * stride + sizeof(header), prepared->center.data(), sizeof(prepared->center));
            if (!normals.empty())
                std::memcpy(data + index * stride + 5 * sizeof(float4), prepared->width.data(),
                            sizeof(prepared->width));
        }
        for (auto buffer : {boxes, records}) {
            check(vmaFlushAllocation(_device->native->allocator, buffer->allocation, 0, VK_WHOLE_SIZE),
                  "flush curve data");
            buffer->history.writer = {VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_WRITE_BIT};
        }
        auto command = std::make_shared<BuildCommand>();
        command->target = std::make_shared<VulkanAccelerationStructure>();
        command->target->kind = AS::Kind::curves;
        command->target->primitive_base = primitive_base;
        command->target->curve_records = records;
        command->target->curve_stride_words = static_cast<std::uint32_t>(stride / 4);
        command->inputs = {boxes};
        command->geometry.geometryType = VK_GEOMETRY_TYPE_AABBS_KHR;
        command->geometry.flags = VK_GEOMETRY_OPAQUE_BIT_KHR;
        auto &geometry = command->geometry.geometry.aabbs;
        geometry.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_AABBS_DATA_KHR;
        geometry.data.deviceAddress = address(*boxes);
        geometry.stride = sizeof(VkAabbPositionsKHR);
        command->build.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
        command->range.primitiveCount = static_cast<std::uint32_t>(segments.size());
        return finish(std::move(command));
    } catch (const Failure &failure) {
        return std::unexpected(failure.error);
    } catch (const std::exception &exception) {
        return std::unexpected(error(exception.what()));
    }
}
} // namespace runes::vulkan::detail
