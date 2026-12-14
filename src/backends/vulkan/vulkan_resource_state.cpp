#include "vulkan_device.hpp"
#include "vulkan_resource.hpp"

namespace runes::vulkan::detail {
namespace {
constexpr VkAccessFlags2 write_access = VK_ACCESS_2_MEMORY_WRITE_BIT | VK_ACCESS_2_HOST_WRITE_BIT |
    VK_ACCESS_2_TRANSFER_WRITE_BIT | VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
    VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
    VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;

AccessScope transition(ResourceHistory &history, AccessScope use, bool layout_change = false) {
    AccessScope before;
    if (layout_change || (use.access & write_access) != 0) {
        before = history.writer;
        before.merge(history.readers);
        history.writer = use;
        // Layout transitions themselves write image memory, even for read-only use.
        if (layout_change) { history.writer.access |= VK_ACCESS_2_MEMORY_WRITE_BIT; }
        history.readers = {};
    } else {
        if ((use.stages & ~history.readers.stages) != 0 ||
            (use.access & ~history.readers.access) != 0) {
            before = history.writer;
        }
        history.readers.merge(use);
    }
    return before;
}
} // namespace

void VulkanResourceTracker::acquire(VulkanBuffer &buffer) {
    if (_pending_buffers.contains(&buffer) || _buffers.contains(&buffer))
        throw Failure{error("native acquire must precede all buffer uses", ErrorCode::invalid_binding)};
    _buffers.emplace(&buffer, ResourceHistory{});
}

void VulkanResourceTracker::buffer(VulkanBuffer &buffer, AccessScope scope) {
    _pending_buffers[&buffer].merge(scope);
}

void VulkanResourceTracker::texture(VulkanTexture &texture, VkImageLayout layout, AccessScope scope) {
    auto [it, inserted] = _pending_images.try_emplace(&texture, ImageUse{scope, layout});
    if (!inserted) {
        if (it->second.layout != layout) {
            throw Failure{error("conflicting image layouts in one native operation", ErrorCode::invalid_binding)};
        }
        it->second.scope.merge(scope);
    }
}

void VulkanResourceTracker::flush(NativeDevice &device, VkCommandBuffer command_buffer) {
    std::vector<VkBufferMemoryBarrier2> buffers;
    std::vector<VkImageMemoryBarrier2> images;
    for (const auto &[resource, use] : _pending_buffers) {
        auto [it, inserted] = _buffers.try_emplace(resource, resource->history);
        auto before = transition(it->second, use);
        if (before.stages == 0) { continue; }
        VkBufferMemoryBarrier2 barrier{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2};
        barrier.srcStageMask = before.stages;
        barrier.srcAccessMask = before.access;
        barrier.dstStageMask = use.stages;
        barrier.dstAccessMask = use.access;
        barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.buffer = resource->buffer;
        barrier.size = VK_WHOLE_SIZE;
        buffers.push_back(barrier);
    }
    for (const auto &[resource, use] : _pending_images) {
        auto [it, inserted] = _images.try_emplace(resource, ImageState{resource->history, resource->layout});
        auto &state = it->second;
        const auto changed = state.layout != use.layout;
        auto before = transition(state.history, use.scope, changed);
        if (state.layout == VK_IMAGE_LAYOUT_UNDEFINED) {
            // Also order the first transition after a swapchain acquisition wait.
            before = {VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_NONE};
        }
        if (changed || before.stages != 0) {
            VkImageMemoryBarrier2 barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
            barrier.srcStageMask = before.stages;
            barrier.srcAccessMask = before.access;
            barrier.dstStageMask = use.scope.stages;
            barrier.dstAccessMask = use.scope.access;
            barrier.oldLayout = state.layout;
            barrier.newLayout = use.layout;
            barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            barrier.image = resource->image;
            barrier.subresourceRange = {resource->aspect, 0, resource->mip_count, 0, 1};
            images.push_back(barrier);
        }
        state.layout = use.layout;
    }
    if (!buffers.empty() || !images.empty()) {
        VkDependencyInfo dependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        dependency.bufferMemoryBarrierCount = static_cast<std::uint32_t>(buffers.size());
        dependency.pBufferMemoryBarriers = buffers.data();
        dependency.imageMemoryBarrierCount = static_cast<std::uint32_t>(images.size());
        dependency.pImageMemoryBarriers = images.data();
        device.vk.vkCmdPipelineBarrier2(command_buffer, &dependency);
    }
    _pending_buffers.clear();
    _pending_images.clear();
}

void VulkanResourceTracker::commit() {
    for (const auto &[resource, state] : _buffers) { resource->history = state; }
    for (const auto &[resource, state] : _images) {
        resource->history = state.history;
        resource->layout = state.layout;
    }
}

} // namespace runes::vulkan::detail
