#pragma once

#include "vulkan_device.hpp"
#include "vulkan_resource.hpp"

namespace runes::vulkan::detail {

struct VulkanAccelerationStructure final : rhi::AccelerationStructureState {
    std::shared_ptr<NativeDevice> native;
    std::shared_ptr<VulkanBuffer> storage;
    VkAccelerationStructureKHR handle{};
    VkDeviceAddress address{};
    // Immutable shader inputs. Instance tables contain addresses of shared
    // prototype records, so repeated instances do not duplicate curve data.
    std::shared_ptr<VulkanBuffer> curve_records;
    std::shared_ptr<VulkanBuffer> curve_instances;
    std::uint32_t curve_stride_words{};
    ~VulkanAccelerationStructure() override {
        if (handle) native->vk.vkDestroyAccelerationStructureKHR(native->device, handle, nullptr);
    }
    void *native_handle() const noexcept override { return reinterpret_cast<void *>(handle); }
};

} // namespace runes::vulkan::detail
