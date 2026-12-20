#pragma once

#include "vulkan_resource.hpp"
#include <runes/runtime/rhi/command.hpp>
#include <runes/runtime/rhi/completion.hpp>
#include <functional>

namespace runes::vulkan::detail {

struct Timeline {
    std::shared_ptr<NativeDevice> native;
    VkSemaphore semaphore{};
    bool owns_native{true};
    std::shared_ptr<void> external_owner;
    ~Timeline();
};
struct VulkanCompletion : rhi::Completion {
    std::shared_ptr<Timeline> timeline;
    std::uint64_t value{};
};

struct PendingReadback {
    std::shared_ptr<VulkanBuffer> staging;
    std::shared_ptr<rhi::ReadbackState> result;
};
// Native recording storage has a different lifetime from one submission's
// completion, dependencies and retained resources.
struct SubmissionContext {
    struct DescriptorPool {
        VkDescriptorPool pool{};
        std::vector<VkDescriptorPoolSize> sizes;
        std::uint32_t used_sets{};
    };
    std::shared_ptr<NativeDevice> native;
    VkCommandPool pool{};
    VkCommandBuffer command_buffer{};
    VkQueryPool queries{};
    std::uint32_t query_capacity{};
    void reserve_queries(std::uint32_t count);
    std::vector<DescriptorPool> descriptor_pools;
    // vkUpdateDescriptorSets and parameter uploads consume these arrays
    // synchronously. A context has only one encoder at a time.
    struct BindingScratch {
        std::vector<VkWriteDescriptorSet> writes;
        std::vector<VkDescriptorBufferInfo> buffers;
        std::vector<VkDescriptorImageInfo> images;
        std::vector<VkWriteDescriptorSetAccelerationStructureKHR> accelerations;
        std::vector<std::uint32_t> words;
    } bindings;
    struct ParameterPage {
        std::shared_ptr<VulkanBuffer> buffer;
        std::size_t used{};
    };
    struct ParameterRange {
        std::shared_ptr<VulkanBuffer> buffer;
        VkDeviceSize offset{}, size{};
        bool pooled{};
    };
    // Distinct aligned ranges per dispatch; recycle only after the GPU wait.
    static constexpr std::size_t max_parameter_pages = 8;
    static constexpr std::size_t parameter_page_bytes = 65536;
    std::vector<ParameterPage> parameter_pages;
    std::size_t parameter_cursor{};
    struct TransferBuffer {
        std::shared_ptr<VulkanBuffer> buffer;
        bool used{};
    };
    // Private to one submission until its GPU work and host readbacks finish.
    // Bound both retained bytes and metadata after unusually busy submissions.
    static constexpr std::size_t max_transfer_bytes = 4u * 1024u * 1024u;
    static constexpr std::size_t max_transfer_buffers = 16;
    std::vector<TransferBuffer> transfer_buffers;
    std::size_t transfer_bytes{};
    explicit SubmissionContext(std::shared_ptr<NativeDevice> device) : native{std::move(device)} {}
    void initialize();
    void reset();
    VkDescriptorSet allocate_descriptors(VkDescriptorSetLayout layout, std::span<const VkDescriptorPoolSize> sizes);
    ParameterRange allocate_parameters(std::size_t bytes);
    ParameterRange allocate_transfer(std::size_t bytes);
    void flush_parameters();
    ~SubmissionContext();
};
struct NativeSubmission {
    std::shared_ptr<NativeDevice> native;
    rhi::CommandList commands;
    std::unique_ptr<SubmissionContext> context;
    std::vector<std::shared_ptr<void>> retained;
    std::vector<PendingReadback> readbacks;
    std::vector<VkSemaphoreSubmitInfo> waits, signals;
    std::vector<std::function<void()>> after_submit;
    std::optional<Error> failure;
    std::shared_ptr<VulkanCompletion> completion;
    ~NativeSubmission();
};

} // namespace runes::vulkan::detail
