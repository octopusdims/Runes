#include "build.hpp"
#include "device.hpp"
#include <algorithm>

namespace runes::metal::rt {

std::vector<detail::ResourceUsage> BuildCommand::resource_usages() const {
    constexpr auto stage = detail::PipelineStage::acceleration_build;
    std::vector<detail::ResourceUsage> usages{{target, ir::Access::write, stage},
                                             {scratch, ir::Access::read_write, stage}};
    for (const auto &input : inputs) usages.push_back({input, ir::Access::read, stage});
    if (target) {
        for (const auto &child : target->children) usages.push_back({child, ir::Access::read, stage});
    }
    return usages;
}

std::expected<void, Error> BuildCommand::validate(DeviceId device) const {
    if (!target || !target->handle || !scratch || !scratch->handle || !descriptor) {
        return std::unexpected(Error{.code = ErrorCode::invalid_binding,
                                     .message = "incomplete Metal acceleration build"});
    }
    for (const auto &usage : resource_usages()) {
        if (!usage.resource || !usage.resource->owner || usage.resource->device_id != device) {
            return std::unexpected(Error{.code = ErrorCode::invalid_binding,
                                         .message = "foreign acceleration build resource"});
        }
    }
    return {};
}

std::expected<void, Error> BuildCommand::encode(const detail::NativeCommandContext &context) const {
    if (context.backend != detail::BackendKind::metal || !context.command_buffer) {
        return std::unexpected(Error{.code = ErrorCode::unsupported,
                                     .message = "acceleration build requires Metal"});
    }
    if (auto valid = validate(context.device_id); !valid) return valid;
    auto command_buffer = (__bridge id<MTLCommandBuffer>)context.command_buffer;
    auto encoder = [command_buffer accelerationStructureCommandEncoder];
    if (encoder == nil) {
        return std::unexpected(Error{.code = ErrorCode::execution_failed,
                                     .message = "Metal could not create an acceleration build encoder"});
    }
    for (auto fence : context.wait_fences) {
        [encoder waitForFence:(__bridge id<MTLFence>)fence];
    }
    [encoder buildAccelerationStructure:target->handle
                             descriptor:descriptor
                          scratchBuffer:scratch->handle
                    scratchBufferOffset:0];
    if (context.signal_fence) {
        [encoder updateFence:(__bridge id<MTLFence>)context.signal_fence];
    }
    [encoder endEncoding];
    return {};
}

std::expected<std::shared_ptr<MetalBuffer>, Error> RayTracingDevice::allocate_buffer(
    std::size_t size, MTLResourceOptions options) const {
    if (size > _native.maxBufferLength) {
        return std::unexpected(Error{.code = ErrorCode::invalid_binding,
                                     .message = "acceleration buffer exceeds the Metal allocation limit"});
    }
    auto buffer = std::make_shared<MetalBuffer>();
    buffer->owner = _device;
    buffer->device_id = _device->device_id();
    buffer->element_size = 1;
    buffer->count = size;
    buffer->handle = [_native newBufferWithLength:std::max<std::size_t>(1, size) options:options];
    if (buffer->handle == nil) {
        return std::unexpected(Error{.code = ErrorCode::execution_failed,
                                     .message = "Metal acceleration buffer allocation failed"});
    }
    return buffer;
}

std::expected<std::shared_ptr<AS>, Error> RayTracingDevice::finish(std::shared_ptr<BuildCommand> command) {
    const auto sizes = [_native accelerationStructureSizesWithDescriptor:command->descriptor];
    auto &target = *command->target;
    target.owner = _device;
    target.device_id = _device->device_id();
    target.handle = [_native newAccelerationStructureWithSize:sizes.accelerationStructureSize];
    if (target.handle == nil) {
        return std::unexpected(Error{.code = ErrorCode::execution_failed,
                                     .message = "Metal acceleration structure allocation failed"});
    }
    auto scratch = allocate_buffer(sizes.buildScratchBufferSize, MTLResourceStorageModePrivate);
    if (!scratch) return std::unexpected(scratch.error());
    command->scratch = std::move(*scratch);
    auto stream = _device->default_stream();
    if (!stream) return std::unexpected(stream.error());
    detail::CommandList list;
    list.commands.push_back(std::static_pointer_cast<detail::ExtensionCommand>(command));
    auto submission = detail::submit_commands(_device, *stream, std::move(list));
    if (!submission) return std::unexpected(submission.error());
    if (auto result = (*submission)->wait(); !result) return std::unexpected(result.error());
    return command->target;
}

} // namespace runes::metal::rt
