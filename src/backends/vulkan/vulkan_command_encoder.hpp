#pragma once

#include "vulkan_compiler.hpp"
#include "vulkan_submission.hpp"

namespace runes::vulkan::detail {

// All state changes remain provisional until the command buffer is submitted.
class VulkanCommandEncoder {
    VulkanResourceTracker _resources;

  public:
    NativeSubmission &work;
    explicit VulkanCommandEncoder(NativeSubmission &w) : work{w} {}
    NativeDevice &native() { return *work.native; }
    VkCommandBuffer cb() const { return work.context->command_buffer; }
    void buffer(VulkanBuffer &b, VkPipelineStageFlags2 stage, VkAccessFlags2 access);
    void acquire(VulkanBuffer &b) { _resources.acquire(b); }
    void texture(VulkanTexture &t, VkImageLayout layout, VkPipelineStageFlags2 stage, VkAccessFlags2 access);
    void commit();
    void flush() { _resources.flush(native(), cb()); }
    VkDescriptorSet bind(const ShaderModule &shader, std::span<const rhi::ResourceBinding> resources,
                         DispatchSize dispatch = {}, std::shared_ptr<rhi::BufferState> vertices = {},
                         VkPipelineLayout compute_layout = VK_NULL_HANDLE);
    void encode(const rhi::RecordedCommand &command, DeviceId device);
    void retain(std::shared_ptr<void> resource) { work.retained.push_back(std::move(resource)); }
    std::shared_ptr<VulkanBuffer> staging(std::span<const std::byte> bytes);
    SubmissionContext::ParameterRange parameters(std::span<const std::byte> bytes);
};

} // namespace runes::vulkan::detail
