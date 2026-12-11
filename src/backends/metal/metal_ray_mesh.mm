#include "metal_ray_device.hpp"
#include "metal_ray_build.hpp"
#include "metal_ray_limits.hpp"
#include <limits>
#include <cstring>
#include "raytracing/curve_data.hpp"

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
                index_buffer->count / 3 > maximum ||
                vertex_buffer->count > vertex_buffer->handle.length / sizeof(float3) ||
                index_buffer->count > index_buffer->handle.length / sizeof(std::uint32_t)) {
                return std::unexpected(Error{
                    .code = ErrorCode::invalid_binding,
                    .message =
                        "mesh requires nonempty float3 vertices and flat u32 triangle indices within device limits"});
            }
            auto group = std::make_shared<MetalAccelerationStructure>();
            group->owner = _device;
            group->device_id = device_id;
            const auto limit = raytracing::detail::build_limit(max_triangle_count, _limits.primitives);
            for (std::size_t first = 0; first < index_buffer->count / 3;) {
                const auto count = std::min<std::size_t>(limit, index_buffer->count / 3 - first);
                auto geometry = [MTLAccelerationStructureTriangleGeometryDescriptor descriptor];
                geometry.vertexBuffer = vertex_buffer->handle;
                geometry.vertexStride = sizeof(float3);
                geometry.indexBuffer = index_buffer->handle;
                geometry.indexType = MTLIndexTypeUInt32;
                geometry.triangleCount = count;
                geometry.indexBufferOffset = first * 3 * sizeof(std::uint32_t);
                geometry.opaque = YES;
                auto descriptor = [MTLPrimitiveAccelerationStructureDescriptor descriptor];
                descriptor.geometryDescriptors = @[ geometry ];
                auto command = std::make_shared<BuildCommand>();
                command->target = std::make_shared<MetalAccelerationStructure>();
                command->target->primitive_base = static_cast<std::uint32_t>(first);
                command->inputs = {vertex_buffer, index_buffer};
                command->descriptor = descriptor;
                auto part = finish(std::move(command));
                if (!part)
                    return std::unexpected(part.error());
                group->children.push_back(std::move(*part));
                first += count;
            }
            return group->children.size() == 1 ? group->children.front() : group;
        } catch (const std::exception &error) {
            return std::unexpected(Error{.code = ErrorCode::execution_failed, .message = error.what()});
        }
    }
}

std::expected<std::shared_ptr<AS>, Error>
RayTracingDevice::create_bspline_curves(std::span<const float4> controls, std::span<const std::uint32_t> segments,
                                        std::span<const float3> normals) {
    @autoreleasepool {
        try {
            if (auto valid = raytracing::detail::validate_curves(controls, segments, normals); !valid)
                return std::unexpected(valid.error());
            auto group = std::make_shared<MetalAccelerationStructure>();
            group->owner = _device;
            group->device_id = _device->device_id();
            group->kind = AS::Kind::curves;
            std::shared_ptr<MetalBuffer> points;
            if (normals.empty()) {
                auto storage = allocate_buffer(controls.size_bytes(), MTLResourceStorageModeShared);
                if (!storage)
                    return std::unexpected(storage.error());
                points = std::move(*storage);
                std::memcpy(points->handle.contents, controls.data(), controls.size_bytes());
            }
            const auto limit = raytracing::detail::build_limit(
                std::min<std::uint64_t>(max_triangle_count,
                                        _native.maxBufferLength / ((normals.empty() ? 5u : 9u) * sizeof(float4))),
                _limits.primitives);
            if (!limit)
                return std::unexpected(
                    Error{.code = ErrorCode::unsupported, .message = "Metal reports no curve buffer capacity"});
            for (std::size_t first = 0; first < segments.size();) {
                const auto count = std::min<std::size_t>(limit, segments.size() - first);
                auto part = create_curve_part(controls, segments.subspan(first, count), normals, points,
                                              static_cast<std::uint32_t>(first));
                if (!part)
                    return std::unexpected(part.error());
                auto geometry = std::static_pointer_cast<MetalAccelerationStructure>(*part);
                if (geometry->handle)
                    group->children.push_back(std::move(geometry));
                else
                    group->children.insert(group->children.end(), geometry->children.begin(), geometry->children.end());
                first += count;
            }
            return group->children.size() == 1 ? group->children.front() : group;
        } catch (const std::exception &e) {
            return std::unexpected(Error{.code = ErrorCode::execution_failed, .message = e.what()});
        }
    }
}
std::expected<std::shared_ptr<AS>, Error>
RayTracingDevice::create_curve_part(std::span<const float4> controls, std::span<const std::uint32_t> segments,
                                    std::span<const float3> normals, const std::shared_ptr<MetalBuffer> &points,
                                    std::uint32_t primitive_base) {
    @autoreleasepool {
        try {
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 140000
            if (@available(macOS 14.0, *)) {
                const auto stride = (normals.empty() ? 5u : 9u) * sizeof(float4);
                auto boxes =
                    allocate_buffer(segments.size() * sizeof(MTLAxisAlignedBoundingBox), MTLResourceStorageModeShared);
                if (!boxes)
                    return std::unexpected(boxes.error());
                auto data = allocate_buffer(segments.size() * stride, MTLResourceStorageModeShared);
                if (!data)
                    return std::unexpected(data.error());
                auto *bounds = static_cast<MTLAxisAlignedBoundingBox *>((*boxes)->handle.contents);
                auto *records = static_cast<std::byte *>((*data)->handle.contents);
                for (std::size_t index = 0; index != segments.size(); ++index) {
                    const auto first = segments[index];
                    auto prepared = raytracing::detail::prepare_curve_span(
                        std::span<const float4, 4>{controls.data() + first, 4},
                        normals.empty() ? std::span<const float3>{} : normals.subspan(first, 4));
                    if (!prepared)
                        return std::unexpected(prepared.error());
                    bounds[index].min = MTLPackedFloat3Make(prepared->lower[0], prepared->lower[1], prepared->lower[2]);
                    bounds[index].max = MTLPackedFloat3Make(prepared->upper[0], prepared->upper[1], prepared->upper[2]);
                    const float4 header{normals.empty() ? 0.f : 1.f, 0.f, 0.f, 0.f};
                    std::memcpy(records + index * stride, &header, sizeof(header));
                    std::memcpy(records + index * stride + sizeof(header), prepared->center.data(),
                                sizeof(prepared->center));
                    if (!normals.empty())
                        std::memcpy(records + index * stride + 5 * sizeof(float4), prepared->width.data(),
                                    sizeof(prepared->width));
                }
                auto procedural = [MTLAccelerationStructureBoundingBoxGeometryDescriptor descriptor];
                procedural.boundingBoxBuffer = (*boxes)->handle;
                procedural.boundingBoxStride = sizeof(MTLAxisAlignedBoundingBox);
                procedural.boundingBoxCount = segments.size();
                procedural.primitiveDataBuffer = (*data)->handle;
                procedural.primitiveDataStride = stride;
                procedural.primitiveDataElementSize = stride;
                procedural.opaque = YES;
                auto geometries = [NSMutableArray array];
                std::shared_ptr<AS> native_curves;
                auto command = std::make_shared<BuildCommand>();
                command->target = std::make_shared<MetalAccelerationStructure>();
                command->target->kind = AS::Kind::curves;
                command->target->primitive_base = primitive_base;
                command->inputs = {std::move(*boxes), std::move(*data)};
                if (normals.empty()) {
                    auto indices = allocate_buffer(segments.size_bytes(), MTLResourceStorageModeShared);
                    if (!indices)
                        return std::unexpected(indices.error());
                    std::memcpy((*indices)->handle.contents, segments.data(), segments.size_bytes());
                    auto geometry = [MTLAccelerationStructureCurveGeometryDescriptor descriptor];
                    geometry.controlPointBuffer = points->handle;
                    geometry.controlPointStride = sizeof(float4);
                    geometry.controlPointFormat = MTLAttributeFormatFloat3;
                    geometry.controlPointCount = controls.size();
                    geometry.radiusBuffer = points->handle;
                    geometry.radiusBufferOffset = 3 * sizeof(float);
                    geometry.radiusStride = sizeof(float4);
                    geometry.radiusFormat = MTLAttributeFormatFloat;
                    geometry.indexBuffer = (*indices)->handle;
                    geometry.indexType = MTLIndexTypeUInt32;
                    geometry.segmentCount = segments.size();
                    geometry.segmentControlPointCount = 4;
                    geometry.curveBasis = MTLCurveBasisBSpline;
                    geometry.curveType = MTLCurveTypeRound;
                    geometry.curveEndCaps = MTLCurveEndCapsNone;
                    geometry.opaque = YES;
                    auto native_command = std::make_shared<BuildCommand>();
                    native_command->target = std::make_shared<MetalAccelerationStructure>();
                    native_command->target->kind = AS::Kind::curves;
                    native_command->target->primitive_base = primitive_base;
                    native_command->inputs = {points, std::move(*indices)};
                    auto native_descriptor = [MTLPrimitiveAccelerationStructureDescriptor descriptor];
                    native_descriptor.geometryDescriptors = @[ geometry ];
                    native_command->descriptor = native_descriptor;
                    auto built = finish(std::move(native_command));
                    if (!built)
                        return std::unexpected(built.error());
                    native_curves = std::move(*built);
                }
                [geometries addObject:procedural];
                auto descriptor = [MTLPrimitiveAccelerationStructureDescriptor descriptor];
                descriptor.geometryDescriptors = geometries;
                command->descriptor = descriptor;
                auto built = finish(std::move(command));
                if (!built)
                    return std::unexpected(built.error());
                if (!native_curves)
                    return built;
                // Metal primitive structures cannot mix native curves and
                // bounding boxes. The instance builder expands this immutable
                // geometry group and preserves the caller's instance ID.
                auto group = std::make_shared<MetalAccelerationStructure>();
                group->owner = _device;
                group->device_id = _device->device_id();
                group->kind = AS::Kind::curves;
                group->children = {std::move(native_curves), std::move(*built)};
                return group;
            }
#endif
            return std::unexpected(Error{.code = ErrorCode::unsupported,
                                         .message = "native Metal B-spline curves require macOS 14/MSL 3.1"});
        } catch (const std::exception &e) {
            return std::unexpected(Error{.code = ErrorCode::execution_failed, .message = e.what()});
        }
    }
}

} // namespace runes::metal::detail
