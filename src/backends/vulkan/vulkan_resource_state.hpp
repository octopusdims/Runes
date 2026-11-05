#pragma once

#include <volk.h>
#include <map>

namespace runes::vulkan::detail {

struct VulkanBuffer;
struct VulkanTexture;
struct NativeDevice;

struct AccessScope {
    VkPipelineStageFlags2 stages{};
    VkAccessFlags2 access{};
    void merge(AccessScope other) { stages |= other.stages; access |= other.access; }
};

struct ResourceHistory {
    AccessScope writer;
    // Readers also describe which destination scopes can already see the writer.
    AccessScope readers;
};

// Resource histories belong to allocations, so they survive command lists and
// streams without keeping dead resources alive. All access is under submit_mutex.
// Changes are transactional: only successful queue submission commits them.
class VulkanResourceTracker {
    struct ImageState {
        ResourceHistory history;
        VkImageLayout layout;
    };
    struct ImageUse {
        AccessScope scope;
        VkImageLayout layout;
    };
    std::map<VulkanBuffer *, ResourceHistory> _buffers;
    std::map<VulkanTexture *, ImageState> _images;
    std::map<VulkanBuffer *, AccessScope> _pending_buffers;
    std::map<VulkanTexture *, ImageUse> _pending_images;

public:
    // A native semaphore wait supplies the external memory dependency. Reset
    // only this encoder's provisional history; commit still follows submission.
    void acquire(VulkanBuffer &buffer);
    void buffer(VulkanBuffer &buffer, AccessScope scope);
    void texture(VulkanTexture &texture, VkImageLayout layout, AccessScope scope);
    void flush(NativeDevice &device, VkCommandBuffer command_buffer);
    void commit();
};

} // namespace runes::vulkan::detail
