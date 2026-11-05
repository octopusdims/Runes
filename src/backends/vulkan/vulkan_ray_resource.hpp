#pragma once

#include "vulkan_device.hpp"
#include "vulkan_resource.hpp"

namespace runes::vulkan::detail {

struct VulkanAccelerationStructure final : rhi::AccelerationStructureState {
    std::shared_ptr<NativeDevice> native;
    std::shared_ptr<VulkanBuffer> storage;
    VkAccelerationStructureKHR handle{};
    VkDeviceAddress address{};
    ~VulkanAccelerationStructure() override {
        if (handle) native->vk.vkDestroyAccelerationStructureKHR(native->device, handle, nullptr);
    }
    void *native_handle() const noexcept override { return reinterpret_cast<void *>(handle); }
};

} // namespace runes::vulkan::detail
