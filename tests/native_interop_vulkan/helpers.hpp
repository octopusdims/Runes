#pragma once

#include <runes/interop/vulkan.hpp>
#include <spirv-tools/libspirv.hpp>
#include <array>
#include <atomic>
#include <bit>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <thread>

namespace native_interop_test {
using namespace runes;
namespace vi = runes::vulkan::interop;
template<class T> T take(std::expected<T, Error> result) {
    if (!result) throw std::runtime_error(result.error().describe());
    return std::move(*result);
}
inline void take(std::expected<void, Error> result) {
    if (!result) throw std::runtime_error(result.error().describe());
}
inline void check(bool condition, const char *message) {
    if (!condition) throw std::runtime_error(message);
}
inline void vk_check(VkResult result, const char *message) {
    if (result != VK_SUCCESS) throw std::runtime_error(std::string{message} + ": " + std::to_string(result));
}

// This intentionally uses the public native-device lease and device dispatch
// loader only. No private Runes backend structure or global Vulkan loader.
struct Api {
    vi::NativeDeviceLease lease;
#define NATIVE_TEST_VK_FUNCTIONS(X) \
    X(CreateBuffer) X(DestroyBuffer) X(GetBufferMemoryRequirements) X(AllocateMemory) X(FreeMemory) X(BindBufferMemory) \
    X(CreateSemaphore) X(DestroySemaphore) X(CreateFence) X(DestroyFence) X(WaitForFences) \
    X(CreateCommandPool) X(DestroyCommandPool) X(AllocateCommandBuffers) X(BeginCommandBuffer) X(EndCommandBuffer) \
    X(CreateShaderModule) X(DestroyShaderModule) X(CreateDescriptorSetLayout) X(DestroyDescriptorSetLayout) \
    X(CreateDescriptorPool) X(DestroyDescriptorPool) X(AllocateDescriptorSets) X(UpdateDescriptorSets) \
    X(CreatePipelineLayout) X(DestroyPipelineLayout) X(CreateComputePipelines) X(DestroyPipeline) \
    X(CmdBindPipeline) X(CmdBindDescriptorSets) X(CmdPushConstants) X(CmdDispatch) X(QueueSubmit2)
#define DECLARE(name) PFN_vk##name name{};
    NATIVE_TEST_VK_FUNCTIONS(DECLARE)
#undef DECLARE
    explicit Api(vi::NativeDeviceLease token) : lease{std::move(token)} {
#define LOAD(name) name = reinterpret_cast<PFN_vk##name>(lease.get_device_proc_addr()(lease.device(), "vk" #name)); check(bool(name), "missing Vulkan device function: " #name);
        NATIVE_TEST_VK_FUNCTIONS(LOAD)
#undef LOAD
    }
};

struct Buffer {
    std::shared_ptr<Api> api;
    VkBuffer handle{};
    VkDeviceMemory memory{};
    VkDeviceSize extent{};
    VkBufferUsageFlags native_usage{};
    std::shared_ptr<std::atomic<unsigned>> destroyed;
    explicit Buffer(std::shared_ptr<Api> a) : api{std::move(a)} {}
    ~Buffer() {
        if (handle) api->DestroyBuffer(api->lease.device(), handle, nullptr);
        if (memory) api->FreeMemory(api->lease.device(), memory, nullptr);
        if (destroyed) ++*destroyed;
    }
    static constexpr VkBufferUsageFlags usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT;
    static std::shared_ptr<Buffer> create(std::shared_ptr<Api> api, std::size_t count, VkBufferUsageFlags flags=usage) {
        auto out = std::make_shared<Buffer>(std::move(api));
        out->extent = std::max<std::size_t>(4, count * 4);
        VkBufferCreateInfo create{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        out->native_usage=flags;
        create.size = out->extent; create.usage = flags;
        create.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        vk_check(out->api->CreateBuffer(out->api->lease.device(), &create, nullptr, &out->handle), "create external buffer");
        VkMemoryRequirements requirements{};
        out->api->GetBufferMemoryRequirements(out->api->lease.device(), out->handle, &requirements);
        const auto properties = out->api->lease.memory_properties();
        std::uint32_t memory_type = properties.memoryTypeCount;
        for (std::uint32_t i = 0; i < properties.memoryTypeCount; ++i)
            if (requirements.memoryTypeBits & (1u << i)) {
                memory_type = i;
                if (properties.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) break;
            }
        check(memory_type < properties.memoryTypeCount, "external buffer has no compatible memory type");
        VkMemoryAllocateInfo allocation{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        allocation.allocationSize = requirements.size; allocation.memoryTypeIndex = memory_type;
        vk_check(out->api->AllocateMemory(out->api->lease.device(), &allocation, nullptr, &out->memory), "allocate external memory");
        vk_check(out->api->BindBufferMemory(out->api->lease.device(), out->handle, out->memory, 0), "bind external memory");
        return out;
    }
    template<class T> vi::BufferImport<T> descriptor(std::size_t count, const std::shared_ptr<Buffer> &self) const {
        return {.device = api->lease, .buffer = handle, .count = count, .byte_extent = extent,
                .usage = native_usage, .current_family = api->lease.queue_family(), .allocation_owner = self};
    }
};
struct Timeline {
    std::shared_ptr<Api> api;
    VkSemaphore handle{};
    explicit Timeline(std::shared_ptr<Api> a) : api{std::move(a)} {}
    ~Timeline() { if (handle) api->DestroySemaphore(api->lease.device(), handle, nullptr); }
    static std::shared_ptr<Timeline> create(std::shared_ptr<Api> api) {
        auto out = std::make_shared<Timeline>(std::move(api));
        VkSemaphoreTypeCreateInfo type{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO};
        type.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
        VkSemaphoreCreateInfo create{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO}; create.pNext = &type;
        vk_check(out->api->CreateSemaphore(out->api->lease.device(), &create, nullptr, &out->handle), "create external timeline");
        return out;
    }
};

// Small deterministic SPIR-V 1.3 fixture, independently validated for Vulkan.
// It has one scalar storage buffer and two scalar push constants (multiply/add).
// Initialize mode evaluates index * multiply + add; otherwise it reads/modifies
// the existing element. All numeric opcodes are standard SPIR-V enumerants.
inline std::vector<std::uint32_t> shader(bool floating, bool initialize) {
    std::vector<std::uint32_t> w{0x07230203, 0x00010300, 0, 31, 0};
    auto emit = [&](std::uint32_t op, std::initializer_list<std::uint32_t> operands) {
        w.push_back((static_cast<std::uint32_t>(operands.size() + 1) << 16) | op);
        w.insert(w.end(), operands.begin(), operands.end());
    };
    const std::uint32_t scalar = floating ? 7 : 3;
    emit(17, {1}); // OpCapability Shader
    emit(14, {0, 1}); // OpMemoryModel Logical GLSL450
    emit(15, {5, 19, 0x6e69616d, 0, 6}); // EntryPoint GLCompute main, GlobalInvocationId
    emit(16, {19, 17, 1, 1, 1}); // LocalSize 1 1 1
    emit(71, {6, 11, 28}); // BuiltIn GlobalInvocationId
    emit(71, {8, 6, 4}); // ArrayStride 4
    emit(72, {9, 0, 35, 0}); emit(71, {9, 2}); // storage Block, member offset 0
    emit(71, {11, 34, 0}); emit(71, {11, 33, 0}); // descriptor set/binding 0
    emit(72, {13, 0, 35, 0}); emit(72, {13, 1, 35, 4}); emit(71, {13, 2});
    emit(19, {1}); emit(33, {2, 1}); emit(21, {3, 32, 0});
    emit(23, {4, 3, 3}); emit(32, {5, 1, 4}); emit(59, {5, 6, 1});
    if (floating) emit(22, {7, 32});
    emit(29, {8, scalar}); emit(30, {9, 8}); emit(32, {10, 12, 9}); emit(59, {10, 11, 12});
    emit(32, {12, 12, scalar}); emit(30, {13, scalar, scalar});
    emit(32, {14, 9, 13}); emit(59, {14, 15, 9}); emit(32, {16, 9, scalar});
    emit(43, {3, 17, 0}); emit(43, {3, 18, 1});
    emit(54, {1, 19, 0, 2}); emit(248, {20});
    emit(61, {4, 21, 6}); emit(81, {3, 22, 21, 0});
    emit(65, {12, 23, 11, 17, 22});
    if (initialize && floating) emit(112, {scalar, 24, 22});
    else if (!initialize) emit(61, {scalar, 24, 23});
    emit(65, {16, 25, 15, 17}); emit(65, {16, 26, 15, 18});
    emit(61, {scalar, 27, 25}); emit(61, {scalar, 28, 26});
    emit(floating ? 133 : 132, {scalar, 29, initialize && !floating ? 22u : 24u, 27});
    emit(floating ? 129 : 128, {scalar, 30, 29, 28});
    emit(62, {23, 30}); emit(253, {}); emit(56, {});
    spvtools::SpirvTools validator{SPV_ENV_VULKAN_1_3};
    std::string messages;
    validator.SetMessageConsumer([&](auto, auto, const spv_position_t &, const char *message) {
        messages += message; messages += '\n';
    });
    if (!validator.Validate(w)) throw std::runtime_error("invalid native SPIR-V fixture: " + messages);
    return w;
}

struct Pipeline {
    std::shared_ptr<Api> api;
    std::shared_ptr<void> target_owner;
    VkShaderModule module{};
    VkDescriptorSetLayout descriptor_layout{};
    VkDescriptorPool descriptor_pool{};
    VkDescriptorSet descriptor{};
    VkPipelineLayout layout{};
    VkPipeline pipeline{};
    explicit Pipeline(std::shared_ptr<Api> a) : api{std::move(a)} {}
    ~Pipeline() {
        const auto device = api->lease.device();
        if (pipeline) api->DestroyPipeline(device, pipeline, nullptr);
        if (layout) api->DestroyPipelineLayout(device, layout, nullptr);
        if (descriptor_pool) api->DestroyDescriptorPool(device, descriptor_pool, nullptr);
        if (descriptor_layout) api->DestroyDescriptorSetLayout(device, descriptor_layout, nullptr);
        if (module) api->DestroyShaderModule(device, module, nullptr);
    }
    static std::shared_ptr<Pipeline> create(std::shared_ptr<Api> api, VkBuffer target, VkDeviceSize extent,
                                           std::shared_ptr<void> owner, bool floating, bool initialize) {
        auto out = std::make_shared<Pipeline>(std::move(api)); out->target_owner = std::move(owner);
        const auto device = out->api->lease.device();
        const auto words = shader(floating, initialize);
        VkShaderModuleCreateInfo module{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        module.codeSize = words.size() * 4; module.pCode = words.data();
        vk_check(out->api->CreateShaderModule(device, &module, nullptr, &out->module), "create native shader");
        VkDescriptorSetLayoutBinding binding{0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        VkDescriptorSetLayoutCreateInfo dl{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        dl.bindingCount = 1; dl.pBindings = &binding;
        vk_check(out->api->CreateDescriptorSetLayout(device, &dl, nullptr, &out->descriptor_layout), "create native descriptor layout");
        VkDescriptorPoolSize size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1};
        VkDescriptorPoolCreateInfo pool{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        pool.maxSets = 1; pool.poolSizeCount = 1; pool.pPoolSizes = &size;
        vk_check(out->api->CreateDescriptorPool(device, &pool, nullptr, &out->descriptor_pool), "create native descriptor pool");
        VkDescriptorSetAllocateInfo alloc{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        alloc.descriptorPool = out->descriptor_pool; alloc.descriptorSetCount = 1; alloc.pSetLayouts = &out->descriptor_layout;
        vk_check(out->api->AllocateDescriptorSets(device, &alloc, &out->descriptor), "allocate native descriptor");
        VkDescriptorBufferInfo info{target, 0, extent};
        VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        write.dstSet = out->descriptor; write.descriptorCount = 1; write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        write.pBufferInfo = &info;
        out->api->UpdateDescriptorSets(device, 1, &write, 0, nullptr);
        VkPushConstantRange push{VK_SHADER_STAGE_COMPUTE_BIT, 0, 8};
        VkPipelineLayoutCreateInfo layout{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        layout.setLayoutCount = 1; layout.pSetLayouts = &out->descriptor_layout;
        layout.pushConstantRangeCount = 1; layout.pPushConstantRanges = &push;
        vk_check(out->api->CreatePipelineLayout(device, &layout, nullptr, &out->layout), "create native pipeline layout");
        VkComputePipelineCreateInfo pipeline{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        pipeline.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
        pipeline.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT; pipeline.stage.module = out->module; pipeline.stage.pName = "main";
        pipeline.layout = out->layout;
        vk_check(out->api->CreateComputePipelines(device, VK_NULL_HANDLE, 1, &pipeline, nullptr, &out->pipeline), "create native compute pipeline");
        return out;
    }
    template<class T> void encode(VkCommandBuffer cb, std::uint32_t count, T multiply, T add) const {
        static_assert(sizeof(T) == 4);
        const std::array<T, 2> constants{multiply, add};
        api->CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
        api->CmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &descriptor, 0, nullptr);
        api->CmdPushConstants(cb, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 8, constants.data());
        api->CmdDispatch(cb, count, 1, 1);
    }
};

struct Job {
    std::shared_ptr<Api> api;
    std::shared_ptr<Pipeline> pipeline;
    std::shared_ptr<Timeline> timeline;
    std::vector<vi::SignalLease> predecessors;
    interop::ProducerStatus status;
    VkCommandPool pool{};
    VkCommandBuffer command{};
    VkFence fence{};
    std::atomic<int> started{0}; // 0 staged, 1 submitted, 2 not submitted
    std::shared_ptr<std::atomic<bool>> publish_gate;
    bool logical_failure{};
    explicit Job(std::shared_ptr<Api> a) : api{std::move(a)} {}
    ~Job() {
        if (fence) api->DestroyFence(api->lease.device(), fence, nullptr);
        if (pool) api->DestroyCommandPool(api->lease.device(), pool, nullptr);
    }
};
struct Pending {
    std::shared_ptr<Job> job;
    std::thread watcher;
    ~Pending() {
        if (!job) return;
        if (job->started.load() == 0) { job->started = 2; job->started.notify_all(); }
        if (job->publish_gate) { job->publish_gate->store(true); job->publish_gate->notify_all(); }
        if (watcher.joinable()) watcher.join();
    }
};
template<class T>
std::unique_ptr<Pending> submit_native(const vi::Context &context, std::shared_ptr<Pipeline> pipeline,
                                      std::shared_ptr<Timeline> timeline, std::uint64_t value,
                                      std::span<const vi::SignalLease> predecessors,
                                      std::uint32_t count, T multiply, T add,
                                      bool logical_failure = false,
                                      std::shared_ptr<std::atomic<bool>> publish_gate = {}) {
    auto pending = std::make_unique<Pending>();
    auto job = std::make_shared<Job>(pipeline->api); pending->job = job;
    job->pipeline = std::move(pipeline); job->timeline = std::move(timeline);
    job->predecessors.assign(predecessors.begin(), predecessors.end());
    job->status = take(interop::ProducerStatus::create());
    job->logical_failure = logical_failure; job->publish_gate = std::move(publish_gate);
    VkCommandPoolCreateInfo pool{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pool.queueFamilyIndex = job->api->lease.queue_family(); pool.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
    vk_check(job->api->CreateCommandPool(job->api->lease.device(), &pool, nullptr, &job->pool), "create external command pool");
    VkCommandBufferAllocateInfo alloc{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    alloc.commandPool = job->pool; alloc.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; alloc.commandBufferCount = 1;
    vk_check(job->api->AllocateCommandBuffers(job->api->lease.device(), &alloc, &job->command), "allocate external command buffer");
    VkFenceCreateInfo fence{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    vk_check(job->api->CreateFence(job->api->lease.device(), &fence, nullptr, &job->fence), "create external fence");
    VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}; begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vk_check(job->api->BeginCommandBuffer(job->command, &begin), "begin external command buffer");
    job->pipeline->encode(job->command, count, multiply, add);
    vk_check(job->api->EndCommandBuffer(job->command), "end external command buffer");
    std::vector<VkSemaphoreSubmitInfo> waits;
    for (const auto &predecessor : predecessors) {
        VkSemaphoreSubmitInfo wait{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
        wait.semaphore = predecessor.semaphore(); wait.value = predecessor.value(); wait.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        waits.push_back(wait);
    }
    VkSemaphoreSubmitInfo signal{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
    signal.semaphore = job->timeline->handle; signal.value = value; signal.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    VkCommandBufferSubmitInfo command{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO}; command.commandBuffer = job->command;
    VkSubmitInfo2 submit{VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
    submit.waitSemaphoreInfoCount = static_cast<std::uint32_t>(waits.size()); submit.pWaitSemaphoreInfos = waits.data();
    submit.commandBufferInfoCount = 1; submit.pCommandBufferInfos = &command;
    submit.signalSemaphoreInfoCount = 1; submit.pSignalSemaphoreInfos = &signal;
    // Start the watcher BEFORE submission: a thread-allocation failure must not
    // release resources that have already become executable on a native queue.
    pending->watcher = std::thread([job] {
        while (job->started.load() == 0) job->started.wait(0);
        if (job->started.load() == 2) return;
        const auto result = job->api->WaitForFences(job->api->lease.device(), 1, &job->fence, VK_TRUE,
                                                  std::numeric_limits<std::uint64_t>::max());
        if (job->publish_gate)
            while (!job->publish_gate->load()) job->publish_gate->wait(false);
        if (result != VK_SUCCESS || job->logical_failure)
            take(job->status.complete(std::unexpected(Error{.code = ErrorCode::execution_failed,
                .message = job->logical_failure ? "controlled external producer failure" : "external Vulkan fence failed"})));
        else take(job->status.complete());
    });
    const auto submitted = vi::with_native_queue(context, [&](const vi::QueueContext &queue) noexcept {
        return job->api->QueueSubmit2(queue.queue, 1, &submit, job->fence);
    });
    job->started = submitted ? 1 : 2; job->started.notify_all();
    take(submitted);
    return pending;
}
inline vi::SignalLease import_job(const vi::Context &context, const Pending &pending, std::uint64_t value) {
    return take(vi::import_signal(context, {.device = pending.job->api->lease,
        .semaphore = pending.job->timeline->handle, .value = value,
        .terminal_status = pending.job->status, .external_owner = pending.job->timeline,
        .predecessors = pending.job->predecessors}));
}
} // namespace native_interop_test
