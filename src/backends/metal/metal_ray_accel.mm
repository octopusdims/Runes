#include "metal_ray_device.hpp"
#include "metal_ray_build.hpp"
#include "metal_ray_limits.hpp"
#include <cmath>
#include <cstring>

namespace runes::metal::detail {
namespace {

bool valid_transform(const float4x4 &transform) {
    const auto &c = transform.columns;
    for (const auto &column : c) {
        for (float value : column.data) if (!std::isfinite(value)) return false;
    }
    if (c[0][3] != 0.f || c[1][3] != 0.f || c[2][3] != 0.f || c[3][3] != 1.f) return false;
    const double determinant =
        static_cast<double>(c[0][0]) * (static_cast<double>(c[1][1]) * c[2][2] - static_cast<double>(c[2][1]) * c[1][2]) -
        static_cast<double>(c[1][0]) * (static_cast<double>(c[0][1]) * c[2][2] - static_cast<double>(c[2][1]) * c[0][2]) +
        static_cast<double>(c[2][0]) * (static_cast<double>(c[0][1]) * c[1][2] - static_cast<double>(c[1][1]) * c[0][2]);
    return determinant != 0. && std::isfinite(determinant);
}

} // namespace

std::expected<std::shared_ptr<AS>, Error> RayTracingDevice::create_accel(
    std::span<const raytracing::Instance> instances) {
    @autoreleasepool {
        try {
            if (!valid_instance_count(instances.size()) ||
                instances.size() > _native.maxBufferLength / sizeof(MTLAccelerationStructureUserIDInstanceDescriptor)) {
                return std::unexpected(Error{.code = ErrorCode::invalid_binding,
                    .message = "instance count must be nonzero and within device limits"});
            }
            std::vector<MTLAccelerationStructureUserIDInstanceDescriptor> packed;
            packed.reserve(instances.size());
            auto command = std::make_shared<BuildCommand>();
            command->target = std::make_shared<MetalAccelerationStructure>();
            command->target->kind = AS::Kind::instances;
            auto native_meshes = [NSMutableArray<id<MTLAccelerationStructure>> arrayWithCapacity:instances.size()];
            for (std::size_t index = 0; index != instances.size(); ++index) {
                const auto &instance = instances[index];
                auto mesh = std::dynamic_pointer_cast<MetalAccelerationStructure>(instance.mesh.state());
                if (!mesh || (mesh->kind != AS::Kind::triangles && mesh->kind != AS::Kind::curves) ||
                    mesh->device_id != _device->device_id() || (!mesh->handle && mesh->children.empty())) {
                    return std::unexpected(Error{.code = ErrorCode::invalid_binding,
                        .message = "instance mesh must belong to the ray tracing device"});
                }
                if (instance.mask > 255u) {
                    return std::unexpected(Error{.code = ErrorCode::invalid_binding,
                        .message = "instance mask must fit eight bits"});
                }
                if (!valid_transform(instance.object_to_world)) {
                    return std::unexpected(Error{.code = ErrorCode::invalid_binding,
                        .message = "instance transform must be finite, affine and invertible"});
                }
                const auto append = [&](const std::shared_ptr<AS> &part) {
                    auto child = std::dynamic_pointer_cast<MetalAccelerationStructure>(part);
                    MTLAccelerationStructureUserIDInstanceDescriptor descriptor{};
                    for (unsigned column = 0; column != 4; ++column) {
                        const auto &c = instance.object_to_world.columns[column];
                        descriptor.transformationMatrix.columns[column] = MTLPackedFloat3Make(c[0], c[1], c[2]);
                    }
                    descriptor.options = MTLAccelerationStructureInstanceOptionDisableTriangleCulling;
                    descriptor.mask = instance.mask;
                    descriptor.intersectionFunctionTableOffset = 0;
                    descriptor.accelerationStructureIndex = static_cast<std::uint32_t>(packed.size());
                    descriptor.userID = static_cast<std::uint32_t>(index);
                    packed.push_back(descriptor);
                    [native_meshes addObject:child->handle];
                    command->target->children.push_back(std::move(child));
                };
                if (mesh->handle)
                    append(mesh);
                else
                    for (const auto &part : mesh->children)
                        append(part);
                if (!valid_instance_count(packed.size()) || packed.size() > _native.maxBufferLength / sizeof(packed[0]))
                    return std::unexpected(
                        Error{.code = ErrorCode::unsupported,
                              .message = "expanded curve instance count exceeds the Metal acceleration limit"});
            }
            auto input = allocate_buffer(packed.size() * sizeof(packed[0]), MTLResourceStorageModeShared);
            if (!input) return std::unexpected(input.error());
            std::memcpy((*input)->handle.contents, packed.data(), packed.size() * sizeof(packed[0]));
            auto descriptor = [MTLInstanceAccelerationStructureDescriptor descriptor];
            descriptor.instanceDescriptorType = MTLAccelerationStructureInstanceDescriptorTypeUserID;
            descriptor.instanceDescriptorBuffer = (*input)->handle;
            descriptor.instanceDescriptorStride = sizeof(packed[0]);
            descriptor.instanceCount = packed.size();
            descriptor.instancedAccelerationStructures = native_meshes;
            command->inputs.push_back(std::move(*input));
            command->descriptor = descriptor;
            return finish(std::move(command));
        } catch (const std::exception &error) {
            return std::unexpected(Error{.code = ErrorCode::execution_failed, .message = error.what()});
        }
    }
}

} // namespace runes::metal::detail
