#include "metal_ray_device.hpp"
#include "metal_ray_build.hpp"
#include "metal_ray_limits.hpp"
#include <limits>

namespace runes::metal::detail {

std::expected<std::shared_ptr<AS>, Error>
RayTracingDevice::create_mesh(const std::shared_ptr<rhi::BufferState> &vertices,
                              const std::shared_ptr<rhi::BufferState> &indices) {
    @autoreleasepool {
        try {
            auto vertex_buffer = std::dynamic_pointer_cast<MetalBuffer>(vertices);
            auto index_buffer = std::dynamic_pointer_cast<MetalBuffer>(indices);
            const auto device_id = _device->device_id();
            if (!vertex_buffer || !index_buffer || vertex_buffer->device_id != device_id ||
                index_buffer->device_id != device_id || !vertex_buffer->handle || !index_buffer->handle) {
                return std::unexpected(Error{.code = ErrorCode::invalid_binding,
                    .message = "mesh buffers must belong to the ray tracing device"});
            }
            if (vertex_buffer->usage != BufferUsage::acceleration_build_input ||
                index_buffer->usage != BufferUsage::acceleration_build_input) {
                return std::unexpected(Error{.code = ErrorCode::invalid_binding,
                    .message = "mesh buffers require acceleration_build_input usage"});
            }
            constexpr auto maximum = std::numeric_limits<std::uint32_t>::max();
            if (vertex_buffer->type != runes::type_of<float3>() || vertex_buffer->element_size != sizeof(float3) ||
                index_buffer->type != runes::type_of<std::uint32_t>() ||
                index_buffer->element_size != sizeof(std::uint32_t) || vertex_buffer->count == 0 ||
                vertex_buffer->count > maximum || index_buffer->count == 0 || index_buffer->count % 3 != 0 ||
                index_buffer->count / 3 > max_triangle_count) {
                return std::unexpected(Error{.code = ErrorCode::invalid_binding,
                    .message = "mesh requires nonempty float3 vertices and flat u32 triangle indices within device limits"});
            }
            auto geometry = [MTLAccelerationStructureTriangleGeometryDescriptor descriptor];
            geometry.vertexBuffer = vertex_buffer->handle;
            geometry.vertexStride = sizeof(float3);
            geometry.indexBuffer = index_buffer->handle;
            geometry.indexType = MTLIndexTypeUInt32;
            geometry.triangleCount = index_buffer->count / 3;
            geometry.opaque = YES;
            auto descriptor = [MTLPrimitiveAccelerationStructureDescriptor descriptor];
            descriptor.geometryDescriptors = @[geometry];
            auto command = std::make_shared<BuildCommand>();
            command->target = std::make_shared<MetalAccelerationStructure>();
            command->inputs = {std::move(vertex_buffer), std::move(index_buffer)};
            command->descriptor = descriptor;
            return finish(std::move(command));
        } catch (const std::exception &error) {
            return std::unexpected(Error{.code = ErrorCode::execution_failed, .message = error.what()});
        }
    }
}

} // namespace runes::metal::detail
