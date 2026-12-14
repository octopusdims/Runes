#include "vulkan_resource.hpp"
#include "vulkan_compiler.hpp"
#include "vulkan_submission.hpp"
#include "vulkan_command_encoder.hpp"
#include "vulkan_ray_resource.hpp"
#include <cstring>
#include <limits>

namespace runes::vulkan::detail {
SubmissionContext::~SubmissionContext() {
    // Serialize actual pool destruction with recording/submission. Local stalls
    // were observed here after GPU completion; their driver-internal cause is
    // not established.
    std::scoped_lock lock{native->submit_mutex};
    if (queries)
        native->vk.vkDestroyQueryPool(native->device, queries, nullptr);
    for (auto &p : descriptor_pools)
        if (p.pool)
            native->vk.vkDestroyDescriptorPool(native->device, p.pool, nullptr);
    if (pool)
        native->vk.vkDestroyCommandPool(native->device, pool, nullptr);
}
void SubmissionContext::initialize() {
    VkCommandPoolCreateInfo create{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    create.queueFamilyIndex = native->family;
    create.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
    check(native->vk.vkCreateCommandPool(native->device, &create, nullptr, &pool), "create command pool");
    VkCommandBufferAllocateInfo alloc{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    alloc.commandPool = pool;
    alloc.commandBufferCount = 1;
    alloc.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    check(native->vk.vkAllocateCommandBuffers(native->device, &alloc, &command_buffer),
          "allocate command buffer");
}
void SubmissionContext::reserve_queries(std::uint32_t count) {
    if (!native->capabilities.gpu_timing || count <= query_capacity) return;
    VkQueryPoolCreateInfo query{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    query.queryType = VK_QUERY_TYPE_TIMESTAMP;
    query.queryCount = count;
    VkQueryPool replacement{};
    check(native->vk.vkCreateQueryPool(native->device, &query, nullptr, &replacement), "create timestamp queries");
    if (queries) native->vk.vkDestroyQueryPool(native->device, queries, nullptr);
    queries = replacement;
    query_capacity = count;
}
void SubmissionContext::reset() {
    // Only the completion worker owns this context, and its GPU wait succeeded.
    // Reset keeps the original buffer handle and the pool's backing allocations.
    check(native->vk.vkResetCommandPool(native->device, pool, 0), "reset command pool");
    for (auto &p : descriptor_pools) {
        if (p.used_sets) {
            check(native->vk.vkResetDescriptorPool(native->device, p.pool, 0), "reset descriptor pool");
            p.used_sets = 0;
        }
    }
    parameter_cursor = 0;
    for (auto &page : parameter_pages) page.used = 0;
    for (auto &transfer : transfer_buffers) transfer.used = false;
}
SubmissionContext::ParameterRange SubmissionContext::allocate_transfer(std::size_t bytes) {
    if (bytes > std::numeric_limits<std::size_t>::max() - 3)
        throw Failure{error("transfer buffer size overflows", ErrorCode::invalid_binding)};
    const auto size = std::max<std::size_t>(4, (bytes + 3) & ~std::size_t{3});
    TransferBuffer *best = nullptr;
    for (auto &entry : transfer_buffers)
        if (!entry.used && entry.buffer->allocation_size >= size &&
            (!best || entry.buffer->allocation_size < best->buffer->allocation_size))
            best = &entry;
    if (best) {
        best->used = true;
        // A recycled context has finished both GPU access and host copies.
        best->buffer->history = {};
        return {best->buffer, 0, size, true};
    }
    auto buffer = allocate_buffer(native, size, true);
    if (transfer_buffers.size() < max_transfer_buffers && size <= max_transfer_bytes - transfer_bytes) {
        transfer_buffers.push_back({buffer, true});
        transfer_bytes += size;
        return {std::move(buffer), 0, size, true};
    }
    return {std::move(buffer), 0, size, false};
}
SubmissionContext::ParameterRange SubmissionContext::allocate_parameters(std::size_t bytes) {
    if (bytes > std::numeric_limits<std::size_t>::max() - 3)
        throw Failure{error("parameter buffer size overflows", ErrorCode::invalid_binding)};
    const auto size = std::max<std::size_t>(4, (bytes + 3) & ~std::size_t{3});
    const auto alignment = std::max<VkDeviceSize>(4, native->properties.limits.minStorageBufferOffsetAlignment);
    if (size <= parameter_page_bytes) {
        while (parameter_cursor < max_parameter_pages) {
            if (parameter_cursor == parameter_pages.size())
                parameter_pages.push_back({allocate_buffer(native, parameter_page_bytes, true)});
            auto &page = parameter_pages[parameter_cursor];
            const auto offset = (page.used + alignment - 1) / alignment * alignment;
            if (offset <= parameter_page_bytes && size <= parameter_page_bytes - offset) {
                page.used = static_cast<std::size_t>(offset) + size;
                return {page.buffer, offset, size, true};
            }
            ++parameter_cursor;
        }
    }
    return {allocate_buffer(native, size, true), 0, size, false};
}
void SubmissionContext::flush_parameters() {
    for (const auto &page : parameter_pages)
        if (page.used)
            check(vmaFlushAllocation(native->allocator, page.buffer->allocation, 0, page.used), "flush parameters");
}
VkDescriptorSet SubmissionContext::allocate_descriptors(VkDescriptorSetLayout layout,
                                                        std::span<const VkDescriptorPoolSize> sizes) {
    constexpr std::uint32_t sets_per_pool = 32;
    auto allocate = [&](DescriptorPool &p, VkDescriptorSet &set) {
        VkDescriptorSetAllocateInfo alloc{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        alloc.descriptorPool = p.pool;
        alloc.descriptorSetCount = 1;
        alloc.pSetLayouts = &layout;
        return native->vk.vkAllocateDescriptorSets(native->device, &alloc, &set);
    };
    auto same_size = [](const VkDescriptorPoolSize &a, const VkDescriptorPoolSize &b) {
        return a.type == b.type && a.descriptorCount == b.descriptorCount;
    };
    for (auto &p : descriptor_pools) {
        if (p.used_sets == sets_per_pool || !std::ranges::equal(p.sizes, sizes, same_size))
            continue;
        VkDescriptorSet set{};
        // Matching counts and no individual frees guarantee capacity here.
        check(allocate(p, set), "allocate descriptor set");
        ++p.used_sets;
        return set;
    }
    std::vector<VkDescriptorPoolSize> capacity{sizes.begin(), sizes.end()};
    for (auto &size : capacity) {
        if (size.descriptorCount > std::numeric_limits<std::uint32_t>::max() / sets_per_pool)
            throw Failure{error("descriptor pool capacity overflow")};
        size.descriptorCount *= sets_per_pool;
    }
    // Establish ownership before creating the native handle, including failure
    // paths where allocation or vector growth throws.
    descriptor_pools.push_back({.sizes = {sizes.begin(), sizes.end()}});
    auto &p = descriptor_pools.back();
    VkDescriptorPoolCreateInfo create{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    create.maxSets = sets_per_pool;
    create.poolSizeCount = static_cast<std::uint32_t>(capacity.size());
    create.pPoolSizes = capacity.data();
    check(native->vk.vkCreateDescriptorPool(native->device, &create, nullptr, &p.pool),
          "create descriptor pool");
    VkDescriptorSet set{};
    check(allocate(p, set), "allocate descriptor set");
    p.used_sets = 1;
    return set;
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
    auto range = work.context->allocate_transfer(bytes.size());
    auto b = std::move(range.buffer);
    if (!bytes.empty())
        std::memcpy(b->mapped, bytes.data(), bytes.size());
    // Transfers copy complete words, so initialize only the trailing padding.
    // Readback allocations are fully written by the GPU and need no CPU clear.
    auto *padding = static_cast<std::byte *>(b->mapped) + bytes.size();
    std::memset(padding, 0, static_cast<std::size_t>(range.size) - bytes.size());
    check(vmaFlushAllocation(native().allocator, b->allocation, 0, range.size), "flush staging buffer");
    b->history.writer = {VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_WRITE_BIT};
    retain(b);
    return b;
}
SubmissionContext::ParameterRange VulkanCommandEncoder::parameters(std::span<const std::byte> bytes) {
    auto range = work.context->allocate_parameters(bytes.size());
    auto &b = *range.buffer;
    auto *mapped = static_cast<std::byte *>(b.mapped) + range.offset;
    if (!bytes.empty())
        std::memcpy(mapped, bytes.data(), bytes.size());
    std::memset(mapped + bytes.size(), 0, static_cast<std::size_t>(range.size) - bytes.size());
    // The first range follows retirement; subsequent ranges are distinct and
    // all host writes precede queue submission and its single host dependency.
    if (!range.offset)
        b.history = {.writer = {VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_WRITE_BIT}};
    if (!range.pooled) {
        check(vmaFlushAllocation(native().allocator, b.allocation, 0, VK_WHOLE_SIZE), "flush parameters");
        retain(range.buffer);
    }
    return range;
}
VkDescriptorSet VulkanCommandEncoder::bind(const ShaderModule &shader, std::span<const rhi::ResourceBinding> resources,
                                           DispatchSize dispatch, std::shared_ptr<rhi::BufferState> vertices,
                                           const VulkanPipeline *compute) {
    if (resources.size() != shader.artifact.parameters.size())
        throw Failure{error("SPIR-V binding count mismatch", ErrorCode::invalid_binding)};
    VkDescriptorSet set = work.context->allocate_descriptors(shader.set_layout, shader.descriptor_sizes);
    const auto count = resources.size() + 2;
    std::vector<VkWriteDescriptorSet> writes;
    writes.reserve(count);
    std::vector<VkDescriptorBufferInfo> buffers;
    buffers.reserve(count);
    std::vector<VkDescriptorImageInfo> images;
    // VkWriteDescriptorSet stores pointers into this vector until vkUpdateDescriptorSets.
    std::size_t image_count = count;
    for (const auto &b : shader.artifact.parameters) image_count += b.texture_count;
    images.reserve(image_count);
    std::vector<VkWriteDescriptorSetAccelerationStructureKHR> accelerations;
    accelerations.reserve(count);
    // Keep the push range and metadata in a single temporary allocation.
    // Spilled values precede the variable-length ray tracing tables.
    const auto header_words = 4 + resources.size();
    const auto push_words = shader.artifact.uses_push_constants ? shader.artifact.value_words : 0u;
    const auto value_base = push_words ? 0u : header_words;
    std::vector<std::uint32_t> words(header_words + shader.artifact.value_words);
    words[push_words] = dispatch.x;
    words[push_words + 1] = dispatch.y;
    words[push_words + 2] = dispatch.z;
    const auto stage = shader.artifact.entry == runes::EntryKind::compute  ? VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT
                       : shader.artifact.entry == runes::EntryKind::vertex ? VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT
                                                                           : VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
    auto shader_access = [](runes::ResourceAccess access) -> VkAccessFlags2 {
        return access == runes::ResourceAccess::read    ? VK_ACCESS_2_SHADER_READ_BIT
               : access == runes::ResourceAccess::write ? VK_ACCESS_2_SHADER_WRITE_BIT
                                                        : VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT;
    };
    auto write_buffer = [&](std::uint32_t slot, VulkanBuffer &b,
                            runes::ResourceAccess access = runes::ResourceAccess::read, VkDeviceSize offset = 0,
                            VkDeviceSize range = VK_WHOLE_SIZE) {
        buffer(b, stage, shader_access(access));
        buffers.push_back({b.buffer, offset, range == VK_WHOLE_SIZE ? b.allocation_size : range});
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
        const auto &b = shader.artifact.parameters[k];
        // Compute effects are narrowed after Callable expansion. The tracker
        // merges multiple descriptor slots referencing the same allocation.
        const auto access = compute ? compute->parameter_access[k] : b.access;
        if (b.kind == codegen::SpirvResourceKind::value) {
            if (r.kind != ParameterKind::value || r.value.size() != b.element_stride)
                throw Failure{error("SPIR-V dispatch value layout mismatch", ErrorCode::invalid_binding)};
            std::memcpy(words.data() + value_base + b.binding, r.value.data(), r.value.size());
        } else if (r.buffer) {
            write_buffer(b.binding, dynamic_cast<VulkanBuffer &>(*r.buffer), access);
            words[push_words + 4 + k] = static_cast<unsigned>(r.buffer->count);
        } else if (r.acceleration_structure) {
            auto &a = dynamic_cast<VulkanAccelerationStructure &>(*r.acceleration_structure);
            if (a.kind != rhi::AccelerationStructureState::Kind::instances)
                throw Failure{error("ray queries require an instance structure", ErrorCode::invalid_binding)};
            words[push_words + 4 + k] = static_cast<std::uint32_t>(words.size() - push_words);
            words.push_back(static_cast<std::uint32_t>(a.groups.empty() ? 1 : a.groups.size()));
            const auto append_group = [&](const VulkanAccelerationStructure &part) {
                buffer(*part.storage, stage, VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR);
                for (const auto &child : part.children) {
                    auto &geometry = dynamic_cast<VulkanAccelerationStructure &>(*child);
                    buffer(*geometry.storage, stage, VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR);
                    if (geometry.curve_records)
                        buffer(*geometry.curve_records, stage, VK_ACCESS_2_SHADER_READ_BIT);
                }
                VkDeviceAddress table_address = 0;
                if (part.instance_data) {
                    buffer(*part.instance_data, stage, VK_ACCESS_2_SHADER_READ_BIT);
                    VkBufferDeviceAddressInfo address_info{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
                    address_info.buffer = part.instance_data->buffer;
                    table_address = native().vk.vkGetBufferDeviceAddress(native().device, &address_info);
                }
                words.insert(words.end(), {static_cast<std::uint32_t>(part.address),
                                           static_cast<std::uint32_t>(part.address >> 32),
                                           static_cast<std::uint32_t>(table_address),
                                           static_cast<std::uint32_t>(table_address >> 32), part.instance_base});
            };
            if (a.groups.empty())
                append_group(a);
            else
                for (const auto &part : a.groups)
                    append_group(*part);
            VkWriteDescriptorSetAccelerationStructureKHR info{
                VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR};
            info.accelerationStructureCount = 1;
            info.pAccelerationStructures = a.groups.empty() ? &a.handle : &a.groups.front()->handle;
            accelerations.push_back(info);
            VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
            w.pNext = &accelerations.back();
            w.dstSet = set; w.dstBinding = b.binding; w.descriptorCount = 1;
            w.descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;
            writes.push_back(w);
        } else {
            const auto first = images.size();
            auto append_image = [&](rhi::TextureState &state) {
                auto &t = dynamic_cast<VulkanTexture &>(state);
                texture(t, VK_IMAGE_LAYOUT_GENERAL, stage, shader_access(access));
                const auto view = b.kind == codegen::SpirvResourceKind::sampled_image && t.sampled_view
                                      ? t.sampled_view : t.view;
                images.push_back({VK_NULL_HANDLE, view, VK_IMAGE_LAYOUT_GENERAL});
            };
            if (b.texture_count) {
                if (!r.texture || r.texture->table.size() != b.texture_count)
                    throw Failure{error("invalid texture table length", ErrorCode::invalid_binding)};
                for (const auto &image : r.texture->table) append_image(*image);
            } else if (r.texture) {
                append_image(*r.texture);
            } else {
                images.push_back({dynamic_cast<VulkanSampler &>(*r.sampler).sampler, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED});
            }
            VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
            w.dstSet = set;
            w.dstBinding = b.binding;
            w.descriptorCount = static_cast<std::uint32_t>(images.size() - first);
            w.descriptorType = descriptor_type(b.kind);
            w.pImageInfo = images.data() + first;
            writes.push_back(w);
        }
    }
    if (push_words && !compute)
        throw Failure{error("push constants require a compute pipeline", ErrorCode::invalid_binding)};
    if (push_words)
        native().vk.vkCmdPushConstants(cb(), compute->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, push_words * 4u,
                                        words.data());
    const auto metadata = std::as_bytes(std::span{words}.subspan(push_words));
    if (metadata.size() > native().properties.limits.maxStorageBufferRange)
        throw Failure{error("shader metadata exceeds Vulkan storage buffer range", ErrorCode::unsupported)};
    auto params = parameters(metadata);
    write_buffer(shader.artifact.metadata_binding, *params.buffer, runes::ResourceAccess::read, params.offset,
                 params.size);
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

void VulkanCommandEncoder::encode(const rhi::RecordedCommand &recorded, DeviceId device) {
    std::visit(
        [&](const auto &command) {
            using C = std::decay_t<decltype(command)>;
            if constexpr (std::same_as<C, rhi::DispatchCommand>) {
                auto pipeline = std::dynamic_pointer_cast<VulkanPipeline>(command.pipeline);
                if (!pipeline)
                    throw Failure{error("foreign compute pipeline", ErrorCode::invalid_binding)};
                auto g = command.pipeline->block_size, d = command.dispatch;
                std::array<std::uint32_t, 3> groups{1 + (d.x - 1) / g.x, 1 + (d.y - 1) / g.y,
                                                    1 + (d.z - 1) / g.z};
                for (unsigned i = 0; i < 3; ++i)
                    if (groups[i] > native().properties.limits.maxComputeWorkGroupCount[i])
                        throw Failure{error("dispatch exceeds Vulkan workgroup count limits",
                                            ErrorCode::invalid_binding)};
                auto p = pipeline->pipeline;
                auto set = bind(*pipeline->shader, command.bindings, d, {}, pipeline.get());
                native().vk.vkCmdBindPipeline(cb(), VK_PIPELINE_BIND_POINT_COMPUTE, p);
                native().vk.vkCmdBindDescriptorSets(cb(), VK_PIPELINE_BIND_POINT_COMPUTE, pipeline->layout, 0,
                                                    1, &set, 0, nullptr);
                flush();
                native().vk.vkCmdDispatch(cb(), groups[0], groups[1], groups[2]);
            } else if constexpr (std::same_as<C, rhi::BufferUploadCommand>) {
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
                // Pool capacity may exceed this transfer's padded payload.
                VkBufferCopy copy{0, command.offset, (command.data.size() + 3) & ~std::size_t{3}};
                flush();
                native().vk.vkCmdCopyBuffer(cb(), source->buffer, b.buffer, 1, &copy);
            } else if constexpr (std::same_as<C, rhi::BufferDownloadCommand>) {
                if (command.result->bytes.empty())
                    return;
                auto &b = dynamic_cast<VulkanBuffer &>(*command.source);
                if (command.offset % 4)
                    throw Failure{error("unaligned buffer readback", ErrorCode::invalid_binding)};
                auto transfer = work.context->allocate_transfer(command.result->bytes.size());
                auto target = std::move(transfer.buffer);
                buffer(b, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
                buffer(*target, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
                VkBufferCopy copy{command.offset, 0, transfer.size};
                flush();
                native().vk.vkCmdCopyBuffer(cb(), b.buffer, target->buffer, 1, &copy);
                buffer(*target, VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_READ_BIT);
                work.readbacks.push_back({target, command.result});
            } else if constexpr (std::same_as<C, rhi::BufferCopyCommand>) {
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
            } else if constexpr (std::same_as<C, rhi::TextureUploadCommand>) {
                if (command.data.empty())
                    return;
                auto &t = dynamic_cast<VulkanTexture &>(*command.target);
                auto source = staging(command.data);
                buffer(*source, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
                texture(t, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                        VK_ACCESS_2_TRANSFER_WRITE_BIT);
                VkBufferImageCopy copy{};
                copy.imageSubresource = {t.aspect, command.level, 0, 1};
                copy.imageExtent = {t.level_width(command.level), t.level_height(command.level), 1};
                flush();
                native().vk.vkCmdCopyBufferToImage(cb(), source->buffer, t.image,
                                                   VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);
            } else if constexpr (std::same_as<C, rhi::TextureDownloadCommand>) {
                if (command.result->bytes.empty())
                    return;
                auto &t = dynamic_cast<VulkanTexture &>(*command.source);
                auto target = work.context->allocate_transfer(command.result->bytes.size()).buffer;
                texture(t, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                        VK_ACCESS_2_TRANSFER_READ_BIT);
                buffer(*target, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
                VkBufferImageCopy copy{};
                copy.imageSubresource = {t.aspect, command.level, 0, 1};
                copy.imageExtent = {t.level_width(command.level), t.level_height(command.level), 1};
                flush();
                native().vk.vkCmdCopyImageToBuffer(cb(), t.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                                   target->buffer, 1, &copy);
                buffer(*target, VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_READ_BIT);
                work.readbacks.push_back({target, command.result});
            } else {
                rhi::NativeCommandContext context{rhi::BackendKind::vulkan, device, cb(), {}, nullptr, this};
                if (auto r = command->encode(context); !r)
                    throw Failure{r.error()};
            }
        },
        recorded);
    flush();
}
} // namespace runes::vulkan::detail
