#pragma once

#include "vulkan_device.hpp"
#include "vulkan_resource_state.hpp"

namespace runes::vulkan::detail {

struct VulkanBuffer final : rhi::BufferState {
    std::shared_ptr<NativeDevice> native;
    VkBuffer buffer{};
    VmaAllocation allocation{};
    VkDeviceSize allocation_size{};
    void *mapped{};
    // Borrowed imports retain their allocator without asking VMA to destroy it.
    bool owns_native{true};
    std::shared_ptr<void> external_owner;
    ResourceHistory history;
    ~VulkanBuffer() override;
    void *native_handle() const noexcept override {
        return is_immutable() ? nullptr : reinterpret_cast<void *>(buffer);
    }
};
struct VulkanTexture final : rhi::TextureState {
    std::shared_ptr<NativeDevice> native;
    VkImage image{};
    VkImageView view{}, sampled_view{};
    VmaAllocation allocation{};
    VkFormat vk_format{VK_FORMAT_UNDEFINED};
    VkImageAspectFlags aspect{VK_IMAGE_ASPECT_COLOR_BIT};
    VkImageLayout layout{VK_IMAGE_LAYOUT_UNDEFINED}; // Protected by submit_mutex.
    ResourceHistory history;
    ~VulkanTexture() override;
    void *native_handle() const noexcept override { return reinterpret_cast<void *>(image); }
};
struct VulkanSampler final : rhi::SamplerState {
    std::shared_ptr<NativeDevice> native;
    VkSampler sampler{};
    ~VulkanSampler() override;
    void *native_handle() const noexcept override { return reinterpret_cast<void *>(sampler); }
};

std::shared_ptr<VulkanBuffer> allocate_buffer(std::shared_ptr<NativeDevice> native, std::size_t size, bool host = false,
                                              VkBufferUsageFlags extra_usage = 0);
std::shared_ptr<VulkanTexture> allocate_texture(std::shared_ptr<NativeDevice> native, rhi::TextureDesc desc);

} // namespace runes::vulkan::detail
