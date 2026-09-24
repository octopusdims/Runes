#include "vulkan_common.hpp"
#include "raytracing/resource.hpp"
#include <cstring>

namespace runes::vulkan {
SubmissionContext::~SubmissionContext() {
    if (!native) return;
    // Serialize actual pool destruction with recording/submission. Local stalls
    // were observed here after GPU completion; their driver-internal cause is
    // not established.
    std::scoped_lock lock{native->submit_mutex};
    if (queries)
        native->vk.vkDestroyQueryPool(native->device, queries, nullptr);
    for (auto p : descriptor_pools)
        native->vk.vkDestroyDescriptorPool(native->device, p, nullptr);
    if (pool)
        native->vk.vkDestroyCommandPool(native->device, pool, nullptr);
}
NativeSubmission::~NativeSubmission() {
    // Invalidate recorded references before releasing the referenced resources.
    context.reset();
}
void VulkanCommandEncoder::buffer(VulkanBuffer &b, VkPipelineStageFlags2 stage, VkAccessFlags2 access) {
    _resources.buffer(b, {stage, access});
}
void VulkanCommandEncoder::texture(VulkanTexture &t, VkImageLayout layout, VkPipelineStageFlags2 stage,
                                   VkAccessFlags2 access) {
    _resources.texture(t, layout, {stage, access});
}
void VulkanCommandEncoder::commit() { _resources.commit(); }
std::shared_ptr<VulkanBuffer> VulkanCommandEncoder::staging(std::span<const std::byte> bytes) {
    auto b = allocate_buffer(work.native, bytes.size(), true);
    if (!bytes.empty())
        std::memcpy(b->mapped, bytes.data(), bytes.size());
    // Transfers copy complete words, so initialize only the trailing padding.
    // Readback allocations are fully written by the GPU and need no CPU clear.
    auto *padding = static_cast<std::byte *>(b->mapped) + bytes.size();
    std::memset(padding, 0, static_cast<std::size_t>(b->allocation_size) - bytes.size());
    check(vmaFlushAllocation(native().allocator, b->allocation, 0, VK_WHOLE_SIZE), "flush staging buffer");
    b->history.writer = {VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_WRITE_BIT};
    retain(b);
    return b;
}
VkDescriptorSet VulkanCommandEncoder::bind(const ShaderModule &shader,
                                           std::span<const detail::ResourceBinding> resources,
                                           DispatchSize dispatch,
                                           std::shared_ptr<detail::BufferState> vertices) {
    if (resources.size() != shader.artifact.parameters.size())
        throw Failure{error("SPIR-V binding count mismatch", ErrorCode::invalid_binding)};
    std::map<VkDescriptorType, std::uint32_t> counts;
    for (auto &b : shader.artifact.parameters)
        ++counts[descriptor_type(b.kind)];
    ++counts[VK_DESCRIPTOR_TYPE_STORAGE_BUFFER];
    if (shader.artifact.vertices_binding)
        ++counts[VK_DESCRIPTOR_TYPE_STORAGE_BUFFER];
    std::vector<VkDescriptorPoolSize> sizes;
    for (auto [t, count] : counts)
        sizes.push_back({t, count});
    VkDescriptorPoolCreateInfo pool_create{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pool_create.maxSets = 1;
    pool_create.poolSizeCount = static_cast<unsigned>(sizes.size());
    pool_create.pPoolSizes = sizes.data();
    auto &pools = work.context->descriptor_pools;
    pools.reserve(pools.size() + 1);
    VkDescriptorPool pool{};
    check(native().vk.vkCreateDescriptorPool(native().device, &pool_create, nullptr, &pool),
          "create descriptor pool");
    pools.push_back(pool);
    VkDescriptorSetAllocateInfo alloc{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    alloc.descriptorPool = pool;
    alloc.descriptorSetCount = 1;
    alloc.pSetLayouts = &shader.set_layout;
    VkDescriptorSet set{};
    check(native().vk.vkAllocateDescriptorSets(native().device, &alloc, &set), "allocate descriptor set");
    const auto count = resources.size() + 2;
    std::vector<VkWriteDescriptorSet> writes;
    writes.reserve(count);
    std::vector<VkDescriptorBufferInfo> buffers;
    buffers.reserve(count);
    std::vector<VkDescriptorImageInfo> images;
    images.reserve(count);
    std::vector<VkWriteDescriptorSetAccelerationStructureKHR> accelerations;
    accelerations.reserve(count);
    std::vector<std::uint32_t> metadata(4 + resources.size());
    metadata[0] = dispatch.x;
    metadata[1] = dispatch.y;
    metadata[2] = dispatch.z;
    const auto stage = shader.artifact.entry == ir::EntryKind::compute ? VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT
                       : shader.artifact.entry == ir::EntryKind::vertex ? VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT
                                                                       : VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
    auto shader_access = [](ir::Access access) -> VkAccessFlags2 {
        return access == ir::Access::read ? VK_ACCESS_2_SHADER_READ_BIT
               : access == ir::Access::write ? VK_ACCESS_2_SHADER_WRITE_BIT
                                            : VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT;
    };
    auto write_buffer = [&](std::uint32_t slot, VulkanBuffer &b, ir::Access access = ir::Access::read) {
        buffer(b, stage, shader_access(access));
        buffers.push_back({b.buffer, 0, b.allocation_size});
        VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        w.dstSet = set;
        w.dstBinding = slot;
        w.descriptorCount = 1;
        w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        w.pBufferInfo = &buffers.back();
        writes.push_back(w);
    };
    for (unsigned k = 0; k < resources.size(); ++k) {
        auto &r = resources[k];
        auto &b = shader.artifact.parameters[k];
        if (r.buffer) {
            write_buffer(b.binding, dynamic_cast<VulkanBuffer &>(*r.buffer), b.access);
            metadata[4 + k] = static_cast<unsigned>(r.buffer->count);
        } else if (r.acceleration_structure) {
            auto &a = dynamic_cast<VulkanAccelerationStructure &>(*r.acceleration_structure);
            if (a.kind != detail::AccelerationStructureState::Kind::instances)
                throw Failure{error("ray queries require an instance structure", ErrorCode::invalid_binding)};
            buffer(*a.storage, stage, VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR);
            for (const auto &child : a.children)
                buffer(*dynamic_cast<VulkanAccelerationStructure &>(*child).storage, stage,
                       VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR);
            VkWriteDescriptorSetAccelerationStructureKHR info{
                VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR};
            info.accelerationStructureCount = 1; info.pAccelerationStructures = &a.handle;
            accelerations.push_back(info);
            VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
            w.pNext = &accelerations.back();
            w.dstSet = set; w.dstBinding = b.binding; w.descriptorCount = 1;
            w.descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;
            writes.push_back(w);
        } else {
            VkDescriptorImageInfo info{};
            if (r.texture) {
                auto &t = dynamic_cast<VulkanTexture &>(*r.texture);
                texture(t, VK_IMAGE_LAYOUT_GENERAL, stage, shader_access(b.access));
                info.imageView = t.view;
                info.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
            } else
                info.sampler = dynamic_cast<VulkanSampler &>(*r.sampler).sampler;
            images.push_back(info);
            VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
            w.dstSet = set;
            w.dstBinding = b.binding;
            w.descriptorCount = 1;
            w.descriptorType = descriptor_type(b.kind);
            w.pImageInfo = &images.back();
            writes.push_back(w);
        }
    }
    auto params = staging(std::as_bytes(std::span{metadata}));
    write_buffer(shader.artifact.metadata_binding, *params);
    if (shader.artifact.vertices_binding) {
        if (!vertices) {
            auto dummy = staging({});
            vertices = dummy;
        }
        write_buffer(*shader.artifact.vertices_binding, dynamic_cast<VulkanBuffer &>(*vertices));
        retain(vertices);
    }
    native().vk.vkUpdateDescriptorSets(native().device, static_cast<unsigned>(writes.size()), writes.data(),
                                       0, nullptr);
    return set;
}

void VulkanCommandEncoder::encode(const detail::RecordedCommand &recorded, DeviceId device) {
    std::visit(
        [&](const auto &command) {
            using C = std::decay_t<decltype(command)>;
            if constexpr (std::same_as<C, detail::DispatchCommand>) {
                auto pipeline = std::dynamic_pointer_cast<VulkanPipeline>(command.pipeline);
                if (!pipeline)
                    throw Failure{error("foreign compute pipeline", ErrorCode::invalid_binding)};
                auto g = command.threadgroup, d = command.dispatch;
                std::array<std::uint32_t, 3> groups{1 + (d.x - 1) / g.x, 1 + (d.y - 1) / g.y,
                                                    1 + (d.z - 1) / g.z};
                for (unsigned i = 0; i < 3; ++i)
                    if (groups[i] > native().properties.limits.maxComputeWorkGroupCount[i])
                        throw Failure{error("dispatch exceeds Vulkan workgroup count limits",
                                            ErrorCode::invalid_binding)};
                auto p = pipeline->specialize(g);
                auto set = bind(*pipeline->shader, command.bindings, d);
                native().vk.vkCmdBindPipeline(cb(), VK_PIPELINE_BIND_POINT_COMPUTE, p);
                native().vk.vkCmdBindDescriptorSets(cb(), VK_PIPELINE_BIND_POINT_COMPUTE, pipeline->layout, 0,
                                                    1, &set, 0, nullptr);
                flush();
                native().vk.vkCmdDispatch(cb(), groups[0], groups[1], groups[2]);
            } else if constexpr (std::same_as<C, detail::BufferUploadCommand>) {
                if (command.data.empty())
                    return;
                auto &b = dynamic_cast<VulkanBuffer &>(*command.target);
                if (command.offset % 4 ||
                    (command.data.size() % 4 && command.offset + command.data.size() != b.size_bytes()))
                    throw Failure{error("buffer upload must preserve Vulkan word alignment",
                                        ErrorCode::invalid_binding)};
                auto source = staging(command.data);
                buffer(*source, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
                buffer(b, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
                VkBufferCopy copy{0, command.offset, source->allocation_size};
                flush();
                native().vk.vkCmdCopyBuffer(cb(), source->buffer, b.buffer, 1, &copy);
            } else if constexpr (std::same_as<C, detail::BufferDownloadCommand>) {
                if (command.result->bytes.empty())
                    return;
                auto &b = dynamic_cast<VulkanBuffer &>(*command.source);
                if (command.offset % 4)
                    throw Failure{error("unaligned buffer readback", ErrorCode::invalid_binding)};
                auto target = allocate_buffer(work.native, command.result->bytes.size(), true);
                buffer(b, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
                buffer(*target, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
                VkBufferCopy copy{command.offset, 0, target->allocation_size};
                flush();
                native().vk.vkCmdCopyBuffer(cb(), b.buffer, target->buffer, 1, &copy);
                buffer(*target, VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_READ_BIT);
                work.readbacks.push_back({target, command.result});
            } else if constexpr (std::same_as<C, detail::BufferCopyCommand>) {
                if (!command.count ||
                    (command.source == command.target && command.source_offset == command.target_offset))
                    return;
                auto &a = dynamic_cast<VulkanBuffer &>(*command.source),
                     &b = dynamic_cast<VulkanBuffer &>(*command.target);
                VkBufferCopy copy{command.source_offset * a.element_size,
                                  command.target_offset * b.element_size, command.count * a.element_size};
                if (copy.srcOffset % 4 || copy.dstOffset % 4 || copy.size % 4)
                    throw Failure{error("unaligned buffer copy", ErrorCode::invalid_binding)};
                buffer(a, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
                buffer(b, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
                flush();
                native().vk.vkCmdCopyBuffer(cb(), a.buffer, b.buffer, 1, &copy);
            } else if constexpr (std::same_as<C, detail::TextureUploadCommand>) {
                if (command.data.empty())
                    return;
                auto &t = dynamic_cast<VulkanTexture &>(*command.target);
                auto source = staging(command.data);
                buffer(*source, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
                texture(t, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                        VK_ACCESS_2_TRANSFER_WRITE_BIT);
                VkBufferImageCopy copy{};
                copy.imageSubresource = {t.aspect, 0, 0, 1};
                copy.imageExtent = {t.width, t.height, 1};
                flush();
                native().vk.vkCmdCopyBufferToImage(cb(), source->buffer, t.image,
                                                   VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);
            } else if constexpr (std::same_as<C, detail::TextureDownloadCommand>) {
                if (command.result->bytes.empty())
                    return;
                auto &t = dynamic_cast<VulkanTexture &>(*command.source);
                auto target = allocate_buffer(work.native, command.result->bytes.size(), true);
                texture(t, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                        VK_ACCESS_2_TRANSFER_READ_BIT);
                buffer(*target, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
                VkBufferImageCopy copy{};
                copy.imageSubresource = {t.aspect, 0, 0, 1};
                copy.imageExtent = {t.width, t.height, 1};
                flush();
                native().vk.vkCmdCopyImageToBuffer(cb(), t.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                                   target->buffer, 1, &copy);
                buffer(*target, VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_READ_BIT);
                work.readbacks.push_back({target, command.result});
            } else {
                detail::NativeCommandContext context{
                    detail::BackendKind::vulkan, device, cb(), {}, nullptr, this};
                if (auto r = command->encode(context); !r)
                    throw Failure{r.error()};
            }
        },
        recorded);
    flush();
}
} // namespace runes::vulkan
