#pragma once

#include "vulkan_ray_resource.hpp"
namespace runes::vulkan::detail {

VkDeviceAddress address(const VulkanBuffer &buffer);

class BuildCommand final : public rhi::ExtensionCommand {
  public:
    std::shared_ptr<VulkanAccelerationStructure> target;
    std::shared_ptr<VulkanBuffer> scratch;
    std::vector<std::shared_ptr<VulkanBuffer>> inputs;
    VkAccelerationStructureGeometryKHR geometry{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
    VkAccelerationStructureBuildGeometryInfoKHR build{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
    VkAccelerationStructureBuildRangeInfoKHR range{};

    std::vector<rhi::ResourceUsage> resource_usages() const override;
    std::expected<void, Error> validate(DeviceId device) const override;
    std::expected<void, Error> encode(const rhi::NativeCommandContext &context) const override;
};
} // namespace runes::vulkan::detail
