#include "build.hpp"
#include "device.hpp"
#include <limits>
namespace runes::vulkan::rt {
namespace {
constexpr auto build_stage = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
constexpr auto build_read = VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR;
constexpr auto build_write = VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
} // namespace

VkDeviceAddress address(const VulkanBuffer &buffer) {
    VkBufferDeviceAddressInfo info{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
    info.buffer = buffer.buffer;
    return buffer.native->vk.vkGetBufferDeviceAddress(buffer.native->device, &info);
}

std::vector<detail::ResourceUsage> BuildCommand::resource_usages() const {
    std::vector<detail::ResourceUsage> usages{
        {target, ir::Access::write, detail::PipelineStage::acceleration_build},
        {scratch, ir::Access::read_write, detail::PipelineStage::acceleration_build}};
    for (const auto &input : inputs)
        usages.push_back({input, ir::Access::read, detail::PipelineStage::acceleration_build});
    for (const auto &child : target->children)
        usages.push_back({child, ir::Access::read, detail::PipelineStage::acceleration_build});
    return usages;
}

std::expected<void, Error> BuildCommand::validate(DeviceId device) const {
    for (const auto &usage : resource_usages())
        if (!usage.resource || usage.resource->device_id != device)
            return std::unexpected(error("foreign acceleration build resource", ErrorCode::invalid_binding));
    return {};
}

std::expected<void, Error> BuildCommand::encode(const detail::NativeCommandContext &context) const {
    if (context.backend != detail::BackendKind::vulkan || !context.backend_context)
        return std::unexpected(error("acceleration build requires Vulkan", ErrorCode::unsupported));
    auto &encoder = *static_cast<VulkanCommandEncoder *>(context.backend_context);
    for (const auto &input : inputs) encoder.buffer(*input, build_stage, VK_ACCESS_2_SHADER_READ_BIT);
    for (const auto &child : target->children)
        encoder.buffer(*dynamic_cast<VulkanAccelerationStructure &>(*child).storage, build_stage, build_read);
    encoder.buffer(*target->storage, build_stage, build_write);
    encoder.buffer(*scratch, build_stage, build_read | build_write);
    encoder.flush();
    auto info = build;
    info.pGeometries = &geometry;
    const auto *ranges = &range;
    encoder.native().vk.vkCmdBuildAccelerationStructuresKHR(encoder.cb(), 1, &info, &ranges);
    return {};
}

std::expected<std::shared_ptr<AS>, Error> RayTracingDevice::finish(std::shared_ptr<BuildCommand> command) {
    auto &native = *_device->native;
    auto &build = command->build;
    build.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
    build.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
    build.geometryCount = 1;
    build.pGeometries = &command->geometry;
    VkAccelerationStructureBuildSizesInfoKHR sizes{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
    native.vk.vkGetAccelerationStructureBuildSizesKHR(native.device, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
        &build, &command->range.primitiveCount, &sizes);
    auto &target = *command->target;
    target.native = _device->native;
    target.owner = _device;
    target.device_id = _device->device_id();
    target.storage = allocate_buffer(_device->native, sizes.accelerationStructureSize, false,
        VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT);
    VkAccelerationStructureCreateInfoKHR create{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR};
    create.buffer = target.storage->buffer; create.size = sizes.accelerationStructureSize; create.type = build.type;
    check(native.vk.vkCreateAccelerationStructureKHR(native.device, &create, nullptr, &target.handle),
          "create acceleration structure");
    VkAccelerationStructureDeviceAddressInfoKHR get_address{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR};
    get_address.accelerationStructure = target.handle;
    target.address = native.vk.vkGetAccelerationStructureDeviceAddressKHR(native.device, &get_address);
    const VkDeviceSize alignment = native.acceleration_limits.minAccelerationStructureScratchOffsetAlignment;
    if (sizes.buildScratchSize > std::numeric_limits<std::size_t>::max() - alignment)
        return std::unexpected(error("acceleration scratch size overflows", ErrorCode::invalid_binding));
    command->scratch = allocate_buffer(_device->native, sizes.buildScratchSize + alignment, false,
                                        VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT);
    command->scratch->owner = _device;
    command->scratch->device_id = _device->device_id();
    const auto scratch_address = address(*command->scratch);
    build.scratchData.deviceAddress = (scratch_address + alignment - 1) & ~(alignment - 1);
    build.dstAccelerationStructure = target.handle;
    auto stream = _device->default_stream();
    if (!stream) return std::unexpected(stream.error());
    detail::CommandList list;
    list.commands.push_back(std::static_pointer_cast<detail::ExtensionCommand>(command));
    auto submission = detail::submit_commands(_device, *stream, std::move(list));
    if (!submission) return std::unexpected(submission.error());
    auto result = (*submission)->wait();
    if (!result) return std::unexpected(result.error());
    return command->target;
}
} // namespace runes::vulkan::rt
