#include "metal_ray_device.hpp"
#include "metal_ray_build.hpp"
#include "metal_ray_limits.hpp"
#include <cmath>
#include <cstring>
#include <limits>

namespace runes::metal::detail {
namespace {

bool valid_transform(const float4x4 &transform) {
    const auto &c = transform.columns;
    for (const auto &column : c) {
        for (float value : column.data)
            if (!std::isfinite(value))
                return false;
    }
    if (c[0][3] != 0.f || c[1][3] != 0.f || c[2][3] != 0.f || c[3][3] != 1.f)
        return false;
    const double determinant = static_cast<double>(c[0][0]) *
                                   (static_cast<double>(c[1][1]) * c[2][2] - static_cast<double>(c[2][1]) * c[1][2]) -
                               static_cast<double>(c[1][0]) *
                                   (static_cast<double>(c[0][1]) * c[2][2] - static_cast<double>(c[2][1]) * c[0][2]) +
                               static_cast<double>(c[2][0]) *
                                   (static_cast<double>(c[0][1]) * c[1][2] - static_cast<double>(c[1][1]) * c[0][2]);
    return determinant != 0. && std::isfinite(determinant);
}

} // namespace

std::expected<std::shared_ptr<AS>, Error>
RayTracingDevice::create_accel(std::span<const raytracing::Instance> instances) {
    @autoreleasepool {
        try {
            if (instances.empty() || instances.size() > std::numeric_limits<std::uint32_t>::max())
                return std::unexpected(
                    Error{.code = ErrorCode::invalid_binding, .message = "instance count must fit nonzero u32 IDs"});
            const auto limit = raytracing::detail::build_limit(
                std::min<std::uint64_t>(max_instance_count,
                                        _native.maxBufferLength /
                                            sizeof(MTLAccelerationStructureUserIDInstanceDescriptor)),
                _limits.instances);
            if (!limit)
                return std::unexpected(
                    Error{.code = ErrorCode::unsupported, .message = "Metal reports no instance buffer capacity"});
            auto scene = std::make_shared<MetalAccelerationStructure>();
            scene->kind = AS::Kind::instances;
            scene->owner = _device;
            scene->device_id = _device->device_id();
            std::vector<MTLAccelerationStructureUserIDInstanceDescriptor> packed;
            std::vector<std::uint32_t> primitive_bases;
            bool needs_mapping = false;
            std::shared_ptr<BuildCommand> command;
            auto native_meshes = [NSMutableArray<id<MTLAccelerationStructure>> array];
            const auto flush = [&]() -> std::expected<void, Error> {
                if (packed.empty())
                    return {};
                auto input = allocate_buffer(packed.size() * sizeof(packed[0]), MTLResourceStorageModeShared);
                if (!input)
                    return std::unexpected(input.error());
                std::memcpy((*input)->handle.contents, packed.data(), packed.size() * sizeof(packed[0]));
                if (needs_mapping) {
                    auto bases =
                        allocate_buffer(primitive_bases.size() * sizeof(std::uint32_t), MTLResourceStorageModeShared);
                    if (!bases)
                        return std::unexpected(bases.error());
                    std::memcpy((*bases)->handle.contents, primitive_bases.data(),
                                primitive_bases.size() * sizeof(std::uint32_t));
                    command->target->primitive_bases = std::move(*bases);
                }
                auto descriptor = [MTLInstanceAccelerationStructureDescriptor descriptor];
                descriptor.instanceDescriptorType = MTLAccelerationStructureInstanceDescriptorTypeUserID;
                descriptor.instanceDescriptorBuffer = (*input)->handle;
                descriptor.instanceDescriptorStride = sizeof(packed[0]);
                descriptor.instanceCount = packed.size();
                descriptor.instancedAccelerationStructures = native_meshes;
                command->inputs.push_back(std::move(*input));
                command->descriptor = descriptor;
                auto part = finish(std::move(command));
                if (!part)
                    return std::unexpected(part.error());
                scene->groups.push_back(std::static_pointer_cast<MetalAccelerationStructure>(std::move(*part)));
                packed.clear();
                primitive_bases.clear();
                [native_meshes removeAllObjects];
                needs_mapping = false;
                return {};
            };
            for (std::size_t index = 0; index != instances.size(); ++index) {
                const auto &instance = instances[index];
                auto mesh = std::dynamic_pointer_cast<MetalAccelerationStructure>(instance.mesh.state());
                if (!mesh || (mesh->kind != AS::Kind::triangles && mesh->kind != AS::Kind::curves) ||
                    mesh->device_id != _device->device_id() || (!mesh->handle && mesh->children.empty()))
                    return std::unexpected(Error{.code = ErrorCode::invalid_binding,
                                                 .message = "instance mesh must belong to the ray tracing device"});
                if (instance.mask > 255u)
                    return std::unexpected(
                        Error{.code = ErrorCode::invalid_binding, .message = "instance mask must fit eight bits"});
                if (!valid_transform(instance.object_to_world))
                    return std::unexpected(
                        Error{.code = ErrorCode::invalid_binding,
                              .message = "instance transform must be finite, affine and invertible"});
                const auto append = [&](const std::shared_ptr<AS> &geometry) -> std::expected<void, Error> {
                    auto child = std::static_pointer_cast<MetalAccelerationStructure>(geometry);
                    if (packed.empty()) {
                        command = std::make_shared<BuildCommand>();
                        command->target = std::make_shared<MetalAccelerationStructure>();
                        command->target->kind = AS::Kind::instances;
                    }
                    MTLAccelerationStructureUserIDInstanceDescriptor descriptor{};
                    for (unsigned column = 0; column != 4; ++column) {
                        const auto &c = instance.object_to_world.columns[column];
                        descriptor.transformationMatrix.columns[column] = MTLPackedFloat3Make(c[0], c[1], c[2]);
                    }
                    descriptor.options = MTLAccelerationStructureInstanceOptionDisableTriangleCulling;
                    descriptor.mask = instance.mask;
                    descriptor.accelerationStructureIndex = static_cast<std::uint32_t>(packed.size());
                    descriptor.userID = static_cast<std::uint32_t>(index);
                    packed.push_back(descriptor);
                    primitive_bases.push_back(child->primitive_base);
                    needs_mapping |= child->primitive_base != 0;
                    [native_meshes addObject:child->handle];
                    command->target->children.push_back(std::move(child));
                    return packed.size() == limit ? flush() : std::expected<void, Error>{};
                };
                if (mesh->handle) {
                    if (auto result = append(mesh); !result)
                        return std::unexpected(result.error());
                } else
                    for (const auto &part : mesh->children)
                        if (auto result = append(part); !result)
                            return std::unexpected(result.error());
            }
            if (auto result = flush(); !result)
                return std::unexpected(result.error());
            auto result = scene->groups.size() == 1 ? scene->groups.front() : scene;
            if (_native.argumentBuffersSupport != MTLArgumentBuffersTier2) {
                if (scene->groups.size() != 1 || result->primitive_bases)
                    return std::unexpected(
                        Error{.code = ErrorCode::unsupported,
                              .message = "partitioned Metal ray queries require Tier 2 argument buffers"});
                return result;
            }
            auto structure = [MTLArgumentDescriptor argumentDescriptor];
            structure.dataType = MTLDataTypeInstanceAccelerationStructure;
            structure.index = 0;
            auto bases = [MTLArgumentDescriptor argumentDescriptor];
            bases.dataType = MTLDataTypePointer;
            bases.access = MTLArgumentAccessReadOnly;
            bases.index = 1;
            auto encoder = [_native newArgumentEncoderWithArguments:@[ structure, bases ]];
            // RunesAccelerationPart contains one opaque resource and one pointer.
            if (!encoder || encoder.encodedLength != 2 * sizeof(std::uint64_t))
                return std::unexpected(
                    Error{.code = ErrorCode::unsupported, .message = "unexpected Metal acceleration argument layout"});
            if (scene->groups.size() > _native.maxBufferLength / encoder.encodedLength)
                return std::unexpected(Error{.code = ErrorCode::unsupported,
                                             .message = "Metal scene group table exceeds the allocation limit"});
            auto arguments =
                allocate_buffer(scene->groups.size() * encoder.encodedLength, MTLResourceStorageModeShared);
            if (!arguments)
                return std::unexpected(arguments.error());
            for (std::size_t i = 0; i != scene->groups.size(); ++i) {
                const auto &part = scene->groups[i];
                [encoder setArgumentBuffer:(*arguments)->handle offset:i * encoder.encodedLength];
                [encoder setAccelerationStructure:part->handle atIndex:0];
                [encoder setBuffer:part->primitive_bases ? part->primitive_bases->handle : nil offset:0 atIndex:1];
            }
            result->scene_arguments = std::move(*arguments);
            return result;
        } catch (const std::exception &error) {
            return std::unexpected(Error{.code = ErrorCode::execution_failed, .message = error.what()});
        }
    }
}

} // namespace runes::metal::detail
