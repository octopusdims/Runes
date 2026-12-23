#include "../common/recording.hpp"
#include "../common/backend_device.hpp"
#include "backends/vulkan/vulkan_device.hpp"
#include "backends/vulkan/vulkan_resource.hpp"
#include "backends/vulkan/vulkan_compiler.hpp"
#include "backends/vulkan/vulkan_submission.hpp"
#include "backends/vulkan/vulkan_command_encoder.hpp"
#include <runes/graphics/raster_shader.hpp>
#include <atomic>
#include <bit>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <runes/runtime/diagnostics.hpp>
#include <future>
#include <fstream>
#include <iostream>
#include <set>
#include <thread>

using namespace runes;
namespace {
template <class T> T require(std::expected<T, Error> r) {
    if (!r) throw std::runtime_error{r.error().describe() + '\n' + r.error().generated_source};
    return std::move(*r);
}
void require(std::expected<void, Error> r) {
    if (!r) throw std::runtime_error{r.error().describe()};
}
void check(bool ok, const char *message) {
    if (!ok) throw std::runtime_error{message};
}
void check_device_queues(const Device &device) {
    const auto native = std::dynamic_pointer_cast<vulkan::detail::VulkanDevice>(device.implementation())->native;
    check(native->queues.size() == native->families.size() && native->family < native->queues.size(),
          "Vulkan queue slots must retain the physical family indices");
    for (std::size_t i = 0; i < native->queues.size(); ++i) {
        bool candidate = native->swapchain_supported && native->families[i].queueCount;
#ifdef VK_USE_PLATFORM_WIN32_KHR
        if (candidate) {
            const auto supports = reinterpret_cast<PFN_vkGetPhysicalDeviceWin32PresentationSupportKHR>(
                vkGetInstanceProcAddr(native->instance, "vkGetPhysicalDeviceWin32PresentationSupportKHR"));
            if (supports) candidate = supports(native->physical, static_cast<std::uint32_t>(i));
        }
#endif
        const bool expected = i == native->family || candidate;
        check((native->queues[i] != VK_NULL_HANDLE) == expected, "unexpected Vulkan queue selection");
    }
}
void compute_only_device() {
    auto device = require(vulkan::create_device({.validation = std::getenv("RUNES_VULKAN_VALIDATION") != nullptr,
                                                 .enable_presentation = false}));
    const auto native = std::dynamic_pointer_cast<vulkan::detail::VulkanDevice>(device.implementation())->native;
    check(!native->swapchain_supported, "compute-only device enabled presentation");
    check_device_queues(device);
    Kernel1D fill = [](BufferWrite<unsigned> output) { output.write(0u, 42u); };
    auto pipeline = require(device.compile(fill));
    auto output = device.create_buffer<unsigned>(1);
    CommandEncoder encoder;
    require(encoder.dispatch(pipeline(output), 1u));
    require(require(device.submit(std::move(encoder))).wait());
    check(require(output.download_at(0)) == 42u, "compute-only queue did not complete a dispatch");
    std::set<std::string> names;
    for (const auto &[name, ms] : vulkan::initialization_timings(device))
        check(ms >= 0 && names.insert(name).second, "invalid or duplicate initialization measurement");
    for (auto name : {"loader", "instance_extensions", "create_instance", "enumerate_physical_devices",
                      "features_and_extensions", "ray_tracing", "pipeline_cache", "create_logical_device", "vma"})
        check(names.contains(name), "missing device initialization measurement");
    check(vulkan::initialization_timings(interpreter::create_device()).empty(), "non-Vulkan device had Vulkan timings");
    if (native->ray_tracing) {
        check(native->acceleration_limits.maxGeometryCount == 0, "eagerly queried acceleration limits");
        auto read = [&] { return native->ray_limits().maxGeometryCount; };
        auto first = std::async(std::launch::async, read);
        const auto count = read();
        check(count > 0 && first.get() == count, "concurrent acceleration limits differ");
    }
}
void pipeline_binary_cache(const Device &disabled) {
    namespace fs = std::filesystem;
    Kernel1D fill = [](BufferWrite<unsigned> output) { output.write(0u, 123u); };
    const auto exercise = [&](const Device &device, std::optional<bool> ir_hit = true,
                              std::optional<bool> codegen_hit = true) {
        CompilationDiagnostics d;
        auto pipeline = require(device.compile(fill, {.diagnostics = &d}));
        check(d.optimized_ir_cache_hit == ir_hit && d.codegen_cache_hit == codegen_hit &&
                  d.optimized_ir_cache_lookup_ms.has_value() == ir_hit.has_value() &&
                  d.codegen_cache_lookup_ms.has_value() == codegen_hit.has_value() &&
                  d.spirv_codegen_and_validation_ms.has_value() != codegen_hit.value_or(false) &&
                  d.disk_cache_hit() == d.pipeline_binary_cache_hit && d.memory_cache_hit() == false,
              "Vulkan cache layers reported the wrong stage or skipped work");
        if (ir_hit.value_or(false))
            check(d.preparation.optimization_passes.empty() && d.preparation.optimization_ms == 0,
                  "IR hit repeated optimization or reused old timings");
        CompilationDiagnostics d_again;
        auto again = require(device.compile(fill, {.diagnostics = &d_again}));
        check(d_again.memory_cache_hit() == true && !d_again.optimized_ir_cache_hit &&
                  !d_again.codegen_cache_hit && !d_again.disk_cache_hit(),
              "in-memory reuse performed another disk lookup");
        auto output = device.create_buffer<unsigned>(1);
        CommandEncoder encoder;
        require(encoder.dispatch(pipeline(output), 1u));
        require(require(device.submit(std::move(encoder))).wait());
        check(require(output.download_at(0)) == 123u, "cached Vulkan pipeline changed its result");
        return d.pipeline_binary_cache_hit;
    };
    check(!exercise(disabled, {}, {}).has_value(), "disabled Vulkan binary cache reported a lookup");

    const auto path = fs::temp_directory_path() / ("runes-vk-" +
        std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    check(fs::create_directory(path), "cannot create isolated Vulkan cache directory");
    struct Cleanup {
        fs::path path;
        ~Cleanup() { std::error_code ec; fs::remove_all(path, ec); }
    } cleanup{path};
    {
        const auto budget_path = path / "budget";
        fs::create_directory(budget_path);
        const auto recent = budget_path / "v1-ab-01.rnspv", old = budget_path / "v1-ab-02.rnir";
        const auto other = budget_path / "personal.rnvk", fresh = budget_path / "v1-ab-03.rnvk";
        const auto then = fs::file_time_type::clock::now() - std::chrono::hours(1);
        for (const auto &p : {old, recent, fresh, other}) {
            std::ofstream{p, std::ios::binary}.write("1234", 4);
            fs::last_write_time(p, then);
        }
        runes::detail::ShaderDiskCache budget{{budget_path, 10}, ".rnvk"};
        budget.touch(recent);
        budget.publish(fresh, [](const fs::path &p) {
            return bool(std::ofstream{p, std::ios::binary}.write("1234", 4));
        });
        check(fs::exists(recent) && fs::exists(fresh) && !fs::exists(old) && fs::exists(other),
              "cache budget failed to retain hot, new or unrelated files");
        fs::remove_all(budget_path);
    }
    const auto make = [&] {
        return require(vulkan::create_device({.validation = std::getenv("RUNES_VULKAN_VALIDATION") != nullptr,
                                              .pipeline_cache_directory = path}));
    };
    auto first = exercise(make(), false, false);
    const auto damage = [&](std::string_view suffix) {
        for (const auto &item : fs::directory_iterator(path))
            if (item.path().extension() == suffix) {
                fs::resize_file(item.path(), 4);
                return;
            }
        throw std::runtime_error("missing intermediate cache file");
    };
    damage(".rnspv");
    exercise(make(), true, false);
    damage(".rnir");
    exercise(make(), false, true);
    if (!first) {
        check(!exercise(make()).has_value(), "unavailable Vulkan binary cache reported a lookup");
        std::cout << "Vulkan IR and SPIR-V cache recovery passed, VK_KHR_pipeline_binary unavailable\n";
        return;
    }
    check(!*first, "empty Vulkan cache reported a binary hit");
    fs::path binary;
    for (const auto &file : fs::directory_iterator(path))
        if (file.path().extension() == ".rnvk") binary = file.path();
    check(!binary.empty() && fs::file_size(binary) > 32, "Vulkan cache did not persist the captured binary");
    check(exercise(make()) == true, "another device did not reuse the Vulkan binary");
    fs::resize_file(binary, 32);
    check(exercise(make()) == false, "truncated Vulkan binary did not fall back to compilation");
    check(exercise(make()) == true, "truncated Vulkan binary was not repaired");
    std::cout << "Vulkan IR, SPIR-V and VK_KHR_pipeline_binary cache hits and corruption recovery passed\n";
#ifdef VK_KHR_pipeline_binary
    auto unavailable = make();
    auto native = std::dynamic_pointer_cast<vulkan::detail::VulkanDevice>(unavailable.implementation())->native;
    native->vk.vkGetPipelineKeyKHR = nullptr;
    check(!exercise(unavailable).has_value(), "missing binary extension entry point reported a lookup");
#endif
}

void released_shader_module(const Device &device) {
    Kernel1D kernel = [](BufferWrite<unsigned> output) { output.write(dispatch_id().x, 37u); };
    { auto first = require(device.compile(kernel.with_block_size(ThreadgroupSize::one(32)))); }
    CompilationDiagnostics d;
    auto second = require(device.compile(kernel.with_block_size(ThreadgroupSize::one(16)), {.diagnostics = &d}));
    check(d.backend_cache_hit && d.specialization_cache_hit == false &&
              !d.spirv_codegen_and_validation_ms && d.native_pipeline_creation_ms &&
              second.block_size() == ThreadgroupSize::one(16),
          "changing workgroup shape after release recompiled the shader module");
}

bool same_history(const vulkan::detail::ResourceHistory &a, const vulkan::detail::ResourceHistory &b) {
    return a.writer.stages == b.writer.stages && a.writer.access == b.writer.access &&
           a.readers.stages == b.readers.stages && a.readers.access == b.readers.access;
}

struct BarrierProbe {
    inline static BarrierProbe *active{};
    vulkan::detail::NativeDevice &native;
    PFN_vkCmdPipelineBarrier2 original;
    VkBuffer buffer;
    unsigned barriers{};
    BarrierProbe(vulkan::detail::NativeDevice &device, VkBuffer tracked)
        : native{device}, original{device.vk.vkCmdPipelineBarrier2}, buffer{tracked} {
        active = this;
        native.vk.vkCmdPipelineBarrier2 = record;
    }
    ~BarrierProbe() {
        native.vk.vkCmdPipelineBarrier2 = original;
        active = nullptr;
    }
    static VKAPI_ATTR void VKAPI_CALL record(VkCommandBuffer commands, const VkDependencyInfo *dependency) {
        for (unsigned i = 0; i < dependency->bufferMemoryBarrierCount; ++i) {
            if (dependency->pBufferMemoryBarriers[i].buffer == active->buffer) {
                ++active->barriers;
            }
        }
        active->original(commands, dependency);
    }
};

struct SubmissionPoolProbe {
    inline static SubmissionPoolProbe *active{};
    vulkan::detail::NativeDevice &native;
    VolkDeviceTable original;
    std::atomic<unsigned> command_creates{}, command_destroys{}, command_resets{}, command_buffer_allocations{};
    std::atomic<unsigned> descriptor_creates{}, descriptor_destroys{}, descriptor_resets{};
    std::atomic<unsigned> query_creates{}, query_destroys{};
    std::atomic<bool> fail_next_reset{false};
    std::atomic<VkResult> next_descriptor_result{VK_SUCCESS};
    explicit SubmissionPoolProbe(vulkan::detail::NativeDevice &device) : native{device}, original{device.vk} {
        active = this;
        native.vk.vkCreateCommandPool = create_command;
        native.vk.vkDestroyCommandPool = destroy_command;
        native.vk.vkResetCommandPool = reset_command;
        native.vk.vkAllocateCommandBuffers = allocate_commands;
        native.vk.vkCreateDescriptorPool = create_descriptor;
        native.vk.vkDestroyDescriptorPool = destroy_descriptor;
        native.vk.vkResetDescriptorPool = reset_descriptor;
        native.vk.vkAllocateDescriptorSets = allocate_descriptors;
        native.vk.vkCreateQueryPool = create_query;
        native.vk.vkDestroyQueryPool = destroy_query;
    }
    ~SubmissionPoolProbe() {
        native.vk.vkCreateCommandPool = original.vkCreateCommandPool;
        native.vk.vkDestroyCommandPool = original.vkDestroyCommandPool;
        native.vk.vkResetCommandPool = original.vkResetCommandPool;
        native.vk.vkAllocateCommandBuffers = original.vkAllocateCommandBuffers;
        native.vk.vkCreateDescriptorPool = original.vkCreateDescriptorPool;
        native.vk.vkDestroyDescriptorPool = original.vkDestroyDescriptorPool;
        native.vk.vkResetDescriptorPool = original.vkResetDescriptorPool;
        native.vk.vkAllocateDescriptorSets = original.vkAllocateDescriptorSets;
        native.vk.vkCreateQueryPool = original.vkCreateQueryPool;
        native.vk.vkDestroyQueryPool = original.vkDestroyQueryPool;
        active = nullptr;
    }
    static VKAPI_ATTR VkResult VKAPI_CALL create_command(VkDevice device, const VkCommandPoolCreateInfo *info,
                                                         const VkAllocationCallbacks *allocator, VkCommandPool *pool) {
        auto result = active->original.vkCreateCommandPool(device, info, allocator, pool);
        if (result == VK_SUCCESS) ++active->command_creates;
        return result;
    }
    static VKAPI_ATTR void VKAPI_CALL destroy_command(VkDevice device, VkCommandPool pool,
                                                      const VkAllocationCallbacks *allocator) {
        active->original.vkDestroyCommandPool(device, pool, allocator);
        ++active->command_destroys;
    }
    static VKAPI_ATTR VkResult VKAPI_CALL reset_command(VkDevice device, VkCommandPool pool,
                                                        VkCommandPoolResetFlags flags) {
        if (active->fail_next_reset.exchange(false)) return VK_ERROR_OUT_OF_HOST_MEMORY;
        auto result = active->original.vkResetCommandPool(device, pool, flags);
        if (result == VK_SUCCESS) ++active->command_resets;
        return result;
    }
    static VKAPI_ATTR VkResult VKAPI_CALL allocate_commands(VkDevice device, const VkCommandBufferAllocateInfo *info,
                                                            VkCommandBuffer *commands) {
        auto result = active->original.vkAllocateCommandBuffers(device, info, commands);
        if (result == VK_SUCCESS) active->command_buffer_allocations += info->commandBufferCount;
        return result;
    }
    static VKAPI_ATTR VkResult VKAPI_CALL create_descriptor(VkDevice device, const VkDescriptorPoolCreateInfo *info,
                                                            const VkAllocationCallbacks *allocator,
                                                            VkDescriptorPool *pool) {
        auto result = active->original.vkCreateDescriptorPool(device, info, allocator, pool);
        if (result == VK_SUCCESS) ++active->descriptor_creates;
        return result;
    }
    static VKAPI_ATTR void VKAPI_CALL destroy_descriptor(VkDevice device, VkDescriptorPool pool,
                                                         const VkAllocationCallbacks *allocator) {
        active->original.vkDestroyDescriptorPool(device, pool, allocator);
        ++active->descriptor_destroys;
    }
    static VKAPI_ATTR VkResult VKAPI_CALL reset_descriptor(VkDevice device, VkDescriptorPool pool,
                                                           VkDescriptorPoolResetFlags flags) {
        auto result = active->original.vkResetDescriptorPool(device, pool, flags);
        if (result == VK_SUCCESS) ++active->descriptor_resets;
        return result;
    }
    static VKAPI_ATTR VkResult VKAPI_CALL create_query(VkDevice device, const VkQueryPoolCreateInfo *info,
                                                       const VkAllocationCallbacks *allocator, VkQueryPool *pool) {
        auto result = active->original.vkCreateQueryPool(device, info, allocator, pool);
        if (result == VK_SUCCESS) ++active->query_creates;
        return result;
    }
    static VKAPI_ATTR VkResult VKAPI_CALL allocate_descriptors(VkDevice device, const VkDescriptorSetAllocateInfo *info,
                                                               VkDescriptorSet *sets) {
        const auto result = active->next_descriptor_result.exchange(VK_SUCCESS);
        return result == VK_SUCCESS ? active->original.vkAllocateDescriptorSets(device, info, sets) : result;
    }
    static VKAPI_ATTR void VKAPI_CALL destroy_query(VkDevice device, VkQueryPool pool,
                                                    const VkAllocationCallbacks *allocator) {
        active->original.vkDestroyQueryPool(device, pool, allocator);
        ++active->query_destroys;
    }
};

void read_only_dependencies(Device device) {
    Kernel1D copy = [](BufferRead<std::uint32_t> input, BufferWrite<std::uint32_t> output) {
        output.write(def(0u), input.read(0u) + 1u);
    };
    auto input = device.create_buffer<std::uint32_t>(1);
    auto first = device.create_buffer<std::uint32_t>(1), second = device.create_buffer<std::uint32_t>(1);
    auto pipeline = require(device.compile(copy));
    auto native = std::dynamic_pointer_cast<vulkan::detail::VulkanDevice>(device.implementation())->native;
    auto buffer = std::dynamic_pointer_cast<vulkan::detail::VulkanBuffer>(input.binding().buffer);
    {
        BarrierProbe probe{*native, buffer->buffer};
        CommandEncoder commands;
        require(commands.dispatch(pipeline(input, first), 1u));
        require(commands.dispatch(pipeline(input, second), 1u));
        require(require(device.submit(std::move(commands))).wait());
        check(probe.barriers == 1, "read-only input needs one upload dependency, not a read/read barrier");

        auto other_stream = require(device.create_stream());
        CommandEncoder next;
        require(next.dispatch(pipeline(input, first), 1u));
        require(require(other_stream.submit(std::move(next))).wait());
        check(probe.barriers == 1, "read-only visibility was lost across submissions/streams");
    }
    check(require(first.download())[0] == 1u && require(second.download())[0] == 1u,
          "read-only dependency tracking changed results");
}

void empty_texture_transfers(Device device) {
    for (auto extent : {std::array{0u, 0u}, std::array{0u, 7u}, std::array{9u, 0u}}) {
        auto texture = device.create_texture2d<float4>(extent[0], extent[1]);
        auto native = std::dynamic_pointer_cast<vulkan::detail::VulkanTexture>(texture.binding().texture);
        const auto layout = native->layout;
        const auto history = native->history;
        require(texture.upload(std::span<const float4>{}));
        check(require(texture.download()).empty(), "empty synchronous texture readback failed");

        CommandEncoder commands;
        require(commands.upload(texture, std::span<const float4>{}));
        auto result = require(commands.download(texture));
        require(require(device.submit(std::move(commands))).wait());
        check(require(result.wait()).empty(), "empty recorded texture readback failed");
        check(native->layout == layout && same_history(native->history, history),
              "empty texture transfer changed native resource state");
    }
}

void staging_padding(Device device) {
    vulkan::detail::NativeSubmission work;
    work.native = std::dynamic_pointer_cast<vulkan::detail::VulkanDevice>(device.implementation())->native;
    work.context = std::make_unique<vulkan::detail::SubmissionContext>(work.native);
    work.context->initialize();
    vulkan::detail::VulkanCommandEncoder encoder{work};
    for (std::size_t size = 0; size <= 9; ++size) {
        const std::vector<std::byte> bytes(size, std::byte{0xa5});
        auto staging = encoder.staging(bytes);
        auto *mapped = static_cast<const std::byte *>(staging->mapped);
        for (std::size_t i = 0; i < staging->allocation_size; ++i)
            check(mapped[i] == (i < size ? std::byte{0xa5} : std::byte{0}),
                  "staging payload or transfer padding was not initialized");
    }
}

void transfer_buffer_reuse(Device device) {
    vulkan::detail::NativeSubmission work;
    work.native = std::dynamic_pointer_cast<vulkan::detail::VulkanDevice>(device.implementation())->native;
    work.context = std::make_unique<vulkan::detail::SubmissionContext>(work.native);
    work.context->initialize();
    auto &context = *work.context;
    auto first = context.allocate_transfer(33), second = context.allocate_transfer(33);
    check(first.pooled && second.pooled && first.buffer != second.buffer,
          "transfers in one submission shared writable storage");
    context.reset();
    first.buffer->history = {.writer = {VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT}};
    vulkan::detail::VulkanCommandEncoder encoder{work};
    auto reused = encoder.staging(std::vector<std::byte>(5, std::byte{0x72}));
    check(reused == first.buffer && context.transfer_buffers.size() == 2 &&
              reused->history.writer.access == VK_ACCESS_2_HOST_WRITE_BIT && !reused->history.readers.access,
          "retired staging storage was not reused with fresh host access state");
    const auto *mapped = static_cast<const std::byte *>(reused->mapped);
    for (unsigned i = 0; i < 8; ++i)
        check(mapped[i] == (i < 5 ? std::byte{0x72} : std::byte{0}), "reused transfer padding is stale");
    auto oversized = context.allocate_transfer(vulkan::detail::SubmissionContext::max_transfer_bytes + 1);
    check(!oversized.pooled && context.transfer_bytes == 72, "oversized transfer exceeded the cache budget");
    for (unsigned i = 0; i < vulkan::detail::SubmissionContext::max_transfer_buffers + 2; ++i)
        (void)context.allocate_transfer(64);
    check(context.transfer_buffers.size() == vulkan::detail::SubmissionContext::max_transfer_buffers,
          "transfer cache exceeded its slot limit");

    // A warm large staging buffer must copy only the next request's payload,
    // including at nonzero offsets. Keep neighboring destination words intact.
    auto stream = require(device.create_stream());
    auto data = device.create_buffer<std::uint32_t>(64);
    auto tiny = device.create_buffer<std::uint32_t>(3);
    for (unsigned iteration = 0; iteration < 8; ++iteration) {
        const std::vector<std::uint32_t> initial(64, 0xa5a5a5a5u);
        CommandEncoder fill;
        require(fill.upload(data, std::span{initial}));
        auto whole = require(fill.download(data));
        require(require(stream.submit(std::move(fill))).wait());
        check(require(whole.wait()) == initial, "large staged transfer changed data");
        CommandEncoder update;
        const std::array<std::uint32_t, 3> values{iteration, 19u, 23u};
        require(update.upload(data, std::span{values}, 7));
        auto read = require(update.download(data));
        require(require(stream.submit(std::move(update))).wait());
        auto expected = initial;
        std::copy(values.begin(), values.end(), expected.begin() + 7);
        check(require(read.wait()) == expected, "pooled transfer copied capacity instead of payload");
        CommandEncoder narrow;
        require(narrow.upload(tiny, std::span{values}));
        auto part = require(narrow.download(tiny));
        require(require(stream.submit(std::move(narrow))).wait());
        check(require(part.wait()) == std::vector<std::uint32_t>(values.begin(), values.end()),
              "small pooled readback copied beyond the requested range");
    }
}

void parameter_buffer_reuse(Device device) {
    vulkan::detail::NativeSubmission work;
    work.native = std::dynamic_pointer_cast<vulkan::detail::VulkanDevice>(device.implementation())->native;
    work.context = std::make_unique<vulkan::detail::SubmissionContext>(work.native);
    work.context->initialize();
    vulkan::detail::VulkanCommandEncoder encoder{work};
    const std::vector<std::byte> first(7, std::byte{0xa5}), second(9, std::byte{0xb6});
    auto a = encoder.parameters(first), b = encoder.parameters(second);
    check(a.buffer == b.buffer && b.offset >= a.size && work.context->parameter_pages.size() == 1,
          "parameter page did not provide disjoint ranges");
    const auto alignment = work.native->properties.limits.minStorageBufferOffsetAlignment;
    check(b.offset % alignment == 0 && a.size == 8 && b.size == 12,
          "parameter descriptor offset or range is not aligned");
    check(static_cast<const std::byte *>(a.buffer->mapped)[0] == std::byte{0xa5} &&
              static_cast<const std::byte *>(b.buffer->mapped)[b.offset] == std::byte{0xb6},
          "later parameter data overwrote an earlier dispatch");
    work.context->reset();
    work.retained.clear();
    a.buffer->history = {.writer = {VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_WRITE_BIT},
                         .readers = {VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_READ_BIT}};
    const std::vector<std::byte> smaller(5, std::byte{0xc7});
    auto reused = encoder.parameters(smaller);
    check(reused.buffer == a.buffer && reused.offset == 0 && work.context->parameter_pages.size() == 1,
          "retired parameter capacity was not reused");
    const auto *mapped = static_cast<const std::byte *>(reused.buffer->mapped);
    for (std::size_t i = 0; i < reused.size; ++i)
        check(mapped[i] == (i < smaller.size() ? std::byte{0xc7} : std::byte{0}),
              "reused parameter payload or padding retained old bytes");
    check(reused.buffer->history.writer.access == VK_ACCESS_2_HOST_WRITE_BIT && !reused.buffer->history.readers.access,
          "reused parameter storage retained a retired access history");
    work.context->reset();
    auto grown = encoder.parameters(std::vector<std::byte>(17, std::byte{0xd8}));
    check(grown.buffer == a.buffer && grown.offset == 0 && grown.size == 20,
          "larger parameter data did not adjust its descriptor range");
    const auto before = work.context->parameter_pages.size();
    auto oversized =
        encoder.parameters(std::vector<std::byte>(vulkan::detail::SubmissionContext::parameter_page_bytes + 1));
    check(work.context->parameter_pages.size() == before && !oversized.pooled && oversized.buffer != grown.buffer,
          "oversized parameter data expanded retained storage");
    work.context->parameter_cursor = vulkan::detail::SubmissionContext::max_parameter_pages;
    auto overflow = encoder.parameters(first), next = encoder.parameters(first);
    check(overflow.buffer != next.buffer && !overflow.pooled && work.context->parameter_pages.size() == before,
          "parameter cache limit lost distinct uncached storage");
    work.context->reset();
    auto full = encoder.parameters(std::vector<std::byte>(vulkan::detail::SubmissionContext::parameter_page_bytes));
    auto extra = encoder.parameters(first);
    check(full.buffer != extra.buffer && extra.offset == 0 && work.context->parameter_pages.size() == 2,
          "full parameter page overlapped the next dispatch");
    work.context->flush_parameters();
}

void parameter_metadata_isolation(Device device) {
    Kernel1D copy = [](BufferRead<std::uint32_t> input, BufferWrite<std::uint32_t> output) {
        set_block_size(8);
        const auto i = dispatch_id().x;
        output.write(i, input.read(i) + input.size());
    };
    const auto pipeline = require(device.compile(copy));
    const std::array streams{require(device.create_stream()), require(device.create_stream())};
    struct Expected {
        Readback<std::uint32_t> readback;
        unsigned count, value;
    };
    std::vector<Expected> expected;
    std::vector<Submission> pending;
    // Vary both dispatch extent and resource length within a batch, across
    // concurrent streams, and across retired contexts without waiting per batch.
    for (unsigned batch = 0; batch < 6; ++batch) {
        CommandEncoder commands;
        for (unsigned item = 0; item < 33; ++item) {
            const unsigned count = (item * 17 + batch * 31) % 129 + 1, value = 1000 * batch + item;
            const auto input = require(device.create_buffer<std::uint32_t>(std::vector<std::uint32_t>(count, value)));
            const auto output = device.create_buffer<std::uint32_t>(129);
            require(commands.dispatch(pipeline(input, output), count));
            expected.push_back({require(commands.download(output)), count, value});
        }
        pending.push_back(require(streams[batch % 2].submit(std::move(commands))));
    }
    for (const auto &submission : pending) require(submission.wait());
    for (const auto &item : expected) {
        const auto values = require(item.readback.wait());
        for (unsigned i = 0; i < values.size(); ++i)
            check(values[i] == (i < item.count ? item.value + item.count : 0u),
                  "dispatch extent or resource count metadata leaked between invocations");
    }
}

void concurrent_retirement(Device device) {
    Kernel1D increment = [](BufferRead<std::uint32_t> input, BufferWrite<std::uint32_t> output) {
        const auto i = dispatch_id().x;
        output.write(i, input.read(i) + 1u);
    };
    auto pipeline = require(device.compile(increment));
    auto producer = [&](unsigned offset) {
        auto stream = require(device.create_stream());
        auto input = device.create_buffer<std::uint32_t>(4);
        auto output = device.create_buffer<std::uint32_t>(4);
        for (unsigned batch = 0; batch < 512; ++batch) {
            const std::array<std::uint32_t, 4> values{offset + batch, batch, offset, 0};
            CommandEncoder commands;
            require(commands.upload(input, std::span{values}));
            require(commands.dispatch(pipeline(input, output), 4u));
            auto readback = require(commands.download(output));
            require(require(stream.submit(std::move(commands))).wait());
            const auto actual = require(readback.wait());
            for (unsigned i = 0; i < values.size(); ++i)
                check(actual[i] == values[i] + 1u, "concurrent submission/retirement changed readback");
            // Reuse the stream immediately after completion while another
            // stream records and retires submissions on the same device.
        }
        require(stream.synchronize());
    };
    auto first = std::async(std::launch::async, producer, 1000u);
    auto second = std::async(std::launch::async, producer, 2000u);
    first.get();
    second.get();
}

void submission_context_reuse(Device device) {
    Kernel1D fill = [](BufferWrite<std::uint32_t> output) { output.write(def(0u), 17u); };
    Kernel1D copy = [](BufferRead<std::uint32_t> input, BufferWrite<std::uint32_t> output) {
        output.write(def(0u), input.read(0u) + 1u);
    };
    auto fill_pipeline = require(device.compile(fill));
    auto copy_pipeline = require(device.compile(copy));
    auto input = device.create_buffer<std::uint32_t>(1);
    auto output = device.create_buffer<std::uint32_t>(1);
    const std::array<std::uint32_t, 1> values{31u};
    require(input.upload(std::span{values}));
    require(require(device.default_stream()).synchronize());
    auto native = std::dynamic_pointer_cast<vulkan::detail::VulkanDevice>(device.implementation())->native;
    SubmissionPoolProbe probe{*native};
    {
        auto stream = require(device.create_stream());
        unsigned warm_descriptor_count = 0;
        constexpr std::array dispatch_counts{1u, 96u, 96u, 1u, 96u};
        for (unsigned batch = 0; batch < dispatch_counts.size(); ++batch) {
            const auto dispatches = dispatch_counts[batch];
            CommandEncoder commands;
            for (unsigned i = 0; i < dispatches; ++i) {
                if (i % 2 == 0)
                    require(commands.dispatch(fill_pipeline(output), 1u));
                else
                    require(commands.dispatch(copy_pipeline(input, output), 1u));
            }
            auto readback = require(commands.download(output));
            const auto resets_before = probe.command_resets.load();
            auto submission = require(stream.submit(std::move(commands)));
            auto notified = std::make_shared<std::promise<bool>>();
            auto notification = notified->get_future();
            require(submission.on_complete([&probe, resets_before, notified](auto status) {
                notified->set_value(status && probe.command_resets > resets_before);
            }));
            check(submission.wait_for(std::chrono::seconds{5}), "pooled submission did not complete");
            require(submission.wait());
            check(probe.command_resets > resets_before, "completion became ready before pool reset");
            check(notification.wait_for(std::chrono::seconds{5}) == std::future_status::ready && notification.get(),
                  "completion callback ran before pool reset");
            check(require(readback.wait())[0] == (dispatches == 1 ? 17u : 32u),
                  "reused descriptors or command buffers changed readback");
            const auto profile = require(submission.profile());
            check(!device.capabilities().gpu_timing || profile.gpu_ms.has_value(),
                  "reused timestamp queries lost GPU timing");
            check(probe.command_creates == 1 && probe.command_destroys == 0,
                  "sequential submissions recreated or destroyed their command pool");
            check(probe.command_buffer_allocations == 1,
                  "resetting a reused command pool allocated another command buffer");
            check(probe.descriptor_destroys == 0, "normal retirement destroyed descriptor pools");
            if (batch == 1) warm_descriptor_count = probe.descriptor_creates;
            if (batch > 1)
                check(probe.descriptor_creates == warm_descriptor_count,
                      "warmed descriptor capacity was not reused across workloads");
        }
        check(probe.descriptor_resets > 0, "retirement did not reset descriptor pools");
        check(probe.query_creates == (device.capabilities().gpu_timing ? 1u : 0u) && probe.query_destroys == 0,
              "sequential submissions did not reuse timestamp queries");
        for (auto failure : {VK_ERROR_OUT_OF_POOL_MEMORY, VK_ERROR_FRAGMENTED_POOL}) {
            const auto pools_before = probe.descriptor_creates.load();
            probe.next_descriptor_result = failure;
            CommandEncoder commands;
            require(commands.dispatch(fill_pipeline(output), 1u));
            auto failed = stream.submit(std::move(commands));
            check(!failed, "descriptor allocation failure was hidden by a new pool");
            check(probe.descriptor_creates == pools_before, "failed allocation retried with a new pool");

            CommandEncoder recovery;
            require(recovery.dispatch(fill_pipeline(output), 1u));
            auto readback = require(recovery.download(output));
            require(require(stream.submit(std::move(recovery))).wait());
            check(require(readback.wait())[0] == 17u, "stream did not recover after descriptor failure");
        }
    }
    check(probe.command_destroys == probe.command_creates && probe.descriptor_destroys == probe.descriptor_creates &&
              probe.query_destroys == probe.query_creates,
          "draining a stream did not release every cached native pool");
    {
        auto stream = require(device.implementation()->create_stream());
        require(require(rhi::submit_commands(device.implementation(), stream, {}))->wait());
        probe.fail_next_reset = true;
        auto failed = require(rhi::submit_commands(device.implementation(), stream, {}));
        check(failed->wait_for(std::chrono::seconds{5}), "reset failure did not publish completion");
        check(!failed->wait(), "native pool reset failure was reported as successful completion");
        const auto creates_after_failure = probe.command_creates.load();
        require(require(rhi::submit_commands(device.implementation(), stream, {}))->wait());
        check(probe.command_creates == creates_after_failure + 1, "a context with a failed reset was reused");
    }
    check(probe.command_destroys == probe.command_creates && probe.descriptor_destroys == probe.descriptor_creates &&
              probe.query_destroys == probe.query_creates,
          "reset failure leaked native pools");
}

std::vector<std::uint32_t> partial_groups(Device device) {
    Kernel3D kernel = [](BufferWrite<std::uint32_t> out) {
        ThreadgroupArray<std::uint32_t, 64> shared;
        const auto d = dispatch_id(), t = thread_id(), g = threadgroup_id(), size = threadgroup_size(),
                   extent = dispatch_size();
        const auto local = (t.z * size.y + t.y) * size.x + t.x;
        const auto index = (d.z * extent.y + d.y) * extent.x + d.x;
        shared.write(local, index + 1u);
        threadgroup_barrier();
        Var<std::uint32_t> sum = 0u;
        for_(size.x * size.y * size.z, [&](auto i) {
            const auto x = i % size.x, y = (i / size.x) % size.y, z = i / (size.x * size.y);
            if_((g.x * size.x + x < extent.x) & (g.y * size.y + y < extent.y) & (g.z * size.z + z < extent.z),
                [&] { sum.store(sum.load() + shared.read(i)); });
        });
        threadgroup_barrier();
        shared.write(local, sum.load() + local);
        threadgroup_barrier();
        out.write(index, shared.read(local) + size.x * 1000u + size.y * 100u + size.z * 10u);
    };
    auto result = device.create_buffer<std::uint32_t>(7 * 5 * 3);
    for (auto group : {ThreadgroupSize{4, 3, 2}, ThreadgroupSize{2, 2, 2}, ThreadgroupSize{4, 3, 2}}) {
        auto pipeline = require(device.compile(kernel.with_block_size(group)));
        CommandEncoder commands;
        require(commands.dispatch(pipeline(result), {7, 5, 3}));
        require(require(device.submit(std::move(commands))).wait());
    }
    return require(result.download());
}
void constants_and_layout(Device device) {
    constexpr std::array<std::uint32_t, 7> bits{0x80000000u, 1u,          0x7f800000u, 0xff800000u,
                                                0x7fc01234u, 0xffc54321u, 0x3f800001u};
    Kernel1D constants = [bits](BufferWrite<float> out) {
        set_block_size(1);
        for (unsigned i = 0; i < bits.size(); ++i) out.write(def(i), std::bit_cast<float>(bits[i]));
    };
    auto artifact = require(codegen::compile_spirv(runes::tests::executable(constants)));
    check(artifact.entry == runes::EntryKind::compute && artifact.parameters[0].element_stride == 4 &&
              artifact.assembly.find("LocalSizeId") != std::string::npos,
          "missing SPIR-V reflection");
    auto buffer = device.create_buffer<float>(bits.size());
    auto pipeline = require(device.compile(constants));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(buffer), 1));
    require(require(device.submit(std::move(commands))).wait());
    auto result = require(buffer.download());
    for (unsigned i = 0; i < bits.size(); ++i)
        check(std::bit_cast<std::uint32_t>(result[i]) == bits[i], "float constant bit pattern changed");

    Kernel1D boolean_layout = [](Uniform<bool> a, Uniform<bool2> b, Uniform<bool3> c, Uniform<bool4> d,
                                 BufferRead<float> empty, BufferWrite<std::uint32_t> out) {
        set_block_size(8);
        out.write(def(0u), cast<std::uint32_t>(a.value()) + cast<std::uint32_t>(extract<1>(b.value())) * 2u +
                               cast<std::uint32_t>(extract<2>(c.value())) * 4u +
                               cast<std::uint32_t>(extract<3>(d.value())) * 8u + empty.size());
    };
    auto a = device.create_uniform(true);
    auto b = device.create_uniform(bool2{false, true});
    auto c = device.create_uniform(bool3{false, false, true});
    auto d = device.create_uniform(bool4{false, false, false, true});
    auto empty = device.create_buffer<float>(0);
    auto out = device.create_buffer<std::uint32_t>(1);
    auto bool_pipeline = require(device.compile(boolean_layout));
    CommandEncoder bool_commands;
    require(bool_commands.dispatch(bool_pipeline(a, b, c, d, empty, out), 1));
    require(require(device.submit(std::move(bool_commands))).wait());
    check(require(out.download())[0] == 15 && empty.size() == 0, "byte bool or empty buffer layout mismatch");
}
void atomic_effects(Device device) {
    Kernel1D kernel = [](BufferReadWrite<std::int32_t> counter, BufferWrite<std::int32_t> out) {
        set_block_size(16);
        auto prior = counter.atomic_fetch_add(def(0u), -3);
        out.write(dispatch_id().x, prior + prior);
    };
    auto counter = device.create_buffer<std::int32_t>(1), result = device.create_buffer<std::int32_t>(67);
    auto pipeline = require(device.compile(kernel));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(counter, result), 67));
    require(require(device.submit(std::move(commands))).wait());
    check(require(counter.download())[0] == -201, "atomic expression was evaluated more than once");
    auto values = require(result.download());
    std::set<std::int32_t> distinct(values.begin(), values.end());
    check(distinct.size() == 67 && *distinct.begin() == -396 && *distinct.rbegin() == 0,
          "atomic prior values were not retained");
}
struct EncodingFailure : rhi::ExtensionCommand {
    std::vector<rhi::ResourceUsage> resource_usages() const override { return {}; }
    std::expected<void, Error> validate(DeviceId) const override { return {}; }
    std::expected<void, Error> encode(const rhi::NativeCommandContext &) const override {
        return std::unexpected(Error{.code = ErrorCode::execution_failed, .message = "intentional encoding failure"});
    }
};
struct RetirementGate {
    std::promise<void> reached;
    std::promise<void> release;
    std::shared_future<void> resume{release.get_future().share()};
    std::atomic<bool> opened{false};
    std::atomic<bool> timed_out{false};
    void open() {
        if (!opened.exchange(true)) release.set_value();
    }
};
struct ReleaseRetirementGate {
    std::shared_ptr<RetirementGate> gate;
    ~ReleaseRetirementGate() { gate->open(); }
};
struct RetirementMarker : rhi::ExtensionCommand {
    std::shared_ptr<RetirementGate> gate;
    explicit RetirementMarker(std::shared_ptr<RetirementGate> g) : gate{std::move(g)} {}
    ~RetirementMarker() override {
        gate->reached.set_value();
        gate->timed_out = gate->resume.wait_for(std::chrono::seconds{10}) != std::future_status::ready;
    }
    std::vector<rhi::ResourceUsage> resource_usages() const override { return {}; }
    std::expected<void, Error> validate(DeviceId) const override { return {}; }
    std::expected<void, Error> encode(const rhi::NativeCommandContext &) const override { return {}; }
};
void bounded_submission_cache(Device device) {
    require(require(device.default_stream()).synchronize());
    auto native = std::dynamic_pointer_cast<vulkan::detail::VulkanDevice>(device.implementation())->native;
    SubmissionPoolProbe probe{*native};
    {
        auto stream = require(device.implementation()->create_stream());
        auto gate = std::make_shared<RetirementGate>();
        ReleaseRetirementGate release_on_exit{gate};
        auto reached = gate->reached.get_future();
        rhi::CommandList first;
        first.commands.push_back(std::make_shared<RetirementMarker>(gate));
        std::vector<std::shared_ptr<rhi::Completion>> submissions;
        submissions.push_back(require(rhi::submit_commands(device.implementation(), stream, std::move(first))));
        check(reached.wait_for(std::chrono::seconds{5}) == std::future_status::ready,
              "burst retirement gate was not reached");
        // Prevent the worker from returning any context while the burst is
        // submitted, so this exercises cache overflow deterministically.
        constexpr unsigned burst_size = 33;
        for (unsigned i = 1; i < burst_size; ++i) submissions.push_back(require(rhi::submit_commands(device.implementation(), stream, {})));
        check(probe.command_creates == burst_size && probe.command_destroys == 0,
              "an in-flight submission context was shared or prematurely destroyed");
        gate->open();
        for (const auto &submission : submissions) {
            check(submission->wait_for(std::chrono::seconds{5}), "burst submission did not complete");
            require(submission->wait());
        }
        check(!gate->timed_out, "burst retirement gate timed out");
        check(probe.command_destroys > 0 && probe.command_destroys < probe.command_creates,
              "stream did not bound retained contexts while keeping reusable capacity");
        const auto creates_before = probe.command_creates.load();
        require(require(rhi::submit_commands(device.implementation(), stream, {}))->wait());
        check(probe.command_creates == creates_before, "cache overflow discarded all reusable capacity");
    }
    check(probe.command_buffer_allocations == probe.command_creates,
          "burst contexts allocated more than one command buffer per command pool");
    check(probe.command_destroys == probe.command_creates && probe.descriptor_destroys == probe.descriptor_creates &&
              probe.query_destroys == probe.query_creates,
          "draining a burst left cached native pools alive");
}
void retirement_before_completion(Device device) {
    auto stream = require(device.implementation()->create_stream());
    std::weak_ptr<rhi::StreamImpl> weak_stream = stream;
    auto gate = std::make_shared<RetirementGate>();
    ReleaseRetirementGate release_on_exit{gate};
    auto reached = gate->reached.get_future();
    rhi::CommandList commands;
    commands.commands.push_back(std::make_shared<RetirementMarker>(gate));
    auto completion = require(rhi::submit_commands(device.implementation(), stream, std::move(commands)));
    check(reached.wait_for(std::chrono::seconds{5}) == std::future_status::ready,
          "submission did not release command ownership during retirement");
    check(!completion->ready(), "completion was published before submission resources were retired");

    auto notified = std::make_shared<std::promise<bool>>();
    auto finished = notified->get_future();
    const auto caller = std::this_thread::get_id();
    completion->on_complete([owner = std::move(stream), weak_stream, gate, notified, caller](auto status) mutable {
        // The retirement gate guarantees registration precedes publication, so
        // releasing this last handle exercises destruction on the worker itself.
        const bool worker_callback = std::this_thread::get_id() != caller;
        owner.reset();
        notified->set_value(status && worker_callback && weak_stream.expired() && !gate->timed_out);
    });
    gate->open();
    check(finished.wait_for(std::chrono::seconds{5}) == std::future_status::ready && finished.get(),
          "completion callback could not release the last stream handle on its worker");
    require(completion->wait());
}
void rollback_and_reentrancy(Device device) {
    auto stream = require(device.create_stream());
    auto texture = device.create_texture2d<float4>(2, 2);
    auto native_texture = std::dynamic_pointer_cast<vulkan::detail::VulkanTexture>(texture.binding().texture);
    const auto layout = native_texture->layout;
    const auto history = native_texture->history;
    rhi::CommandList failed;
    failed.commands.push_back(rhi::TextureDownloadCommand{native_texture, std::make_shared<rhi::ReadbackState>()});
    std::get<rhi::TextureDownloadCommand>(failed.commands[0]).result->bytes.resize(64);
    failed.commands.push_back(std::make_shared<EncodingFailure>());
    auto native_stream = require(device.implementation()->create_stream());
    check(!rhi::submit_commands(device.implementation(), native_stream, std::move(failed)), "encoding failure was lost");
    check(native_texture->layout == layout, "failed encoding committed image layout");
    check(same_history(native_texture->history, history), "failed encoding committed resource history");
    require(require(rhi::submit_commands(device.implementation(), native_stream, {}))->wait());
    check(require(texture.download()).size() == 4, "stream did not recover after failed encoding");

    std::promise<bool> finished;
    auto future = finished.get_future();
    auto submission = require(stream.wait(require(stream.signal())));
    require(submission.on_complete([stream, &finished](auto status) mutable {
        if (!status) {
            finished.set_value(false);
            return;
        }
        // Reenter the stream from its completion thread without blocking that thread.
        auto point = stream.signal();
        if (!point) {
            finished.set_value(false);
            return;
        }
        auto nested = stream.wait(*point);
        if (!nested) {
            finished.set_value(false);
            return;
        }
        (void)nested->on_complete([&finished](auto nested_status) { finished.set_value(nested_status.has_value()); });
    }));
    check(future.wait_for(std::chrono::seconds(5)) == std::future_status::ready && future.get(),
          "callback reentrancy stalled");
    require(stream.synchronize());
}
VKAPI_ATTR VkResult VKAPI_CALL fail_submit(VkQueue, std::uint32_t, const VkSubmitInfo2 *, VkFence) {
    return VK_ERROR_OUT_OF_HOST_MEMORY;
}
VKAPI_ATTR VkResult VKAPI_CALL lost_submit(VkQueue, std::uint32_t, const VkSubmitInfo2 *, VkFence) {
    return VK_ERROR_DEVICE_LOST;
}
void pipeline_resource_limits(Device device) {
    using namespace graphics;
    auto vertex =
        make_vertex_shader<EmptyIO, StageIO<Position>>([](VertexInput<EmptyIO>, VertexOutput<StageIO<Position>> out) {
            out.position(dsl::make_float4(0.f, 0.f, 0.f, 1.f));
        });
    using Output = StageIO<Color<0, float4>>;
    auto fragment = make_fragment_shader<EmptyIO, Output>(
        [](FragmentInput<EmptyIO>, FragmentOutput<Output> out) { out.color(dsl::make_float4(1.f, 1.f, 1.f, 1.f)); });
    auto va = require(codegen::compile_spirv(runes::tests::executable(vertex)));
    auto fa = require(codegen::compile_spirv(runes::tests::executable(fragment)));
    auto native = std::dynamic_pointer_cast<vulkan::detail::VulkanDevice>(device.implementation())->native;
    auto &limit = native->properties.limits.maxDescriptorSetStorageBuffers;
    const auto previous = limit;
    // Each stage fits alone, but together their metadata/vertex buffers exceed this limit.
    limit = 2;
    bool rejected = false;
    try {
        (void)vulkan::detail::create_raster_pipeline(native, va, fa);
    } catch (const vulkan::detail::Failure &failure) {
        rejected = failure.error.message.find("pipeline descriptor limits") != std::string::npos;
    }
    // Compute compilation adds diagnostics without replacing the classified error.
    Kernel1D compute = [](BufferWrite<unsigned> out) { out.write(0u, 1u); };
    limit = 0;
    const auto compiled = device.compile(compute);
    limit = previous;
    check(!compiled && compiled.error().code == ErrorCode::unsupported &&
              !compiled.error().generated_source.empty(),
          "compute descriptor limit failure lost classification or diagnostics");
    check(rejected, "combined graphics descriptor limit was not checked before pipeline creation");
    (void)vulkan::detail::create_raster_pipeline(native, std::move(va), std::move(fa));
}
void strict_float_controls(Device device) {
    auto native = std::dynamic_pointer_cast<vulkan::detail::VulkanDevice>(device.implementation())->native;
    Kernel1D kernel = [](BufferRead<float> input, BufferWrite<float> output) {
        const auto i = dispatch_id().x;
        output.write(i, exp(input.read(i)));
    };
    const auto strict = require(codegen::compile_spirv(runes::tests::executable(kernel)));
    const auto relaxed = require(codegen::compile_spirv(runes::tests::executable(kernel), {.fast_math = true}));
    check(strict.uses_strict_float32 && !relaxed.uses_strict_float32,
          "SPIR-V float-control requirements must follow the requested math policy");
    struct Restore {
        vulkan::detail::NativeDevice &native;
        VkPhysicalDeviceFloatControlsProperties original;
        ~Restore() { native.float_controls = original; }
    } restore{*native, native->float_controls};
    native->float_controls.shaderRoundingModeRTEFloat32 = VK_FALSE;
    (void)vulkan::detail::create_module(native, strict);
    native->float_controls = restore.original;
    native->float_controls.shaderSignedZeroInfNanPreserveFloat32 = VK_FALSE;
    bool rejected = false;
    try {
        (void)vulkan::detail::create_module(native, strict);
    } catch (const vulkan::detail::Failure &failure) {
        rejected = failure.error.code == ErrorCode::unsupported;
    }
    check(rejected, "unsupported strict float preservation must fail before native shader creation");
    // An explicitly requested relaxed shader does not claim preservation.
    (void)vulkan::detail::create_module(native, relaxed);
}
void fixed_workgroup(Device device) {
    Kernel2D kernel = [](BufferWrite<std::uint32_t> out) {
        const auto i = dispatch_id();
        out.write(i.y * 16u + i.x, i.x + i.y * 16u);
    };
    auto first = require(device.implementation()->compile(runes::tests::executable_ptr(kernel), {}));
    auto compiled = std::dynamic_pointer_cast<vulkan::detail::VulkanPipeline>(first);
    auto pipeline = require(device.compile(kernel));
    check(compiled && compiled->program->pipeline && compiled->block_size == ThreadgroupSize{8, 8, 1},
          "compile did not create the requested workgroup variant");
    const auto native_pipeline = compiled->program->pipeline;
    auto output = device.create_buffer<std::uint32_t>(256);
    CommandEncoder commands;
    require(commands.dispatch(pipeline(output), DispatchSize::two(16, 16)));
    require(require(device.submit(std::move(commands))).wait());
    check(compiled->program->pipeline == native_pipeline, "first dispatch repeated pipeline creation");
    auto second = std::dynamic_pointer_cast<vulkan::detail::VulkanPipeline>(require(
        device.implementation()->compile(runes::tests::executable_ptr(kernel.with_block_size({4, 4, 1})), {})));
    check(second && second != compiled && second->program->shader == compiled->program->shader && second->program->pipeline != native_pipeline &&
              second->block_size == ThreadgroupSize{4, 4, 1} && compiled->block_size == ThreadgroupSize{8, 8, 1},
          "the shared shader module did not retain independent block-size variants");
    check(!device.compile(kernel.with_block_size({0, 8, 1})), "zero workgroup accepted at compile time");
    check(!device.compile(kernel.with_block_size({device.capabilities().max_threadgroup_size_x + 1, 1, 1})),
          "oversized workgroup accepted at compile time");
    const auto values = require(output.download());
    for (unsigned i = 0; i < values.size(); ++i) check(values[i] == i, "prepared workgroup changed dispatch results");
}
void submission_failures(Device device) {
    auto native = std::dynamic_pointer_cast<vulkan::detail::VulkanDevice>(device.implementation())->native;
    auto stream = require(device.create_stream());
    auto texture = device.create_texture2d<float4>(2, 2);
    auto resource = std::dynamic_pointer_cast<vulkan::detail::VulkanTexture>(texture.binding().texture);
    const auto layout = resource->layout;
    const auto history = resource->history;
    CommandEncoder commands;
    auto readback = require(commands.download(texture));
    auto original = native->vk.vkQueueSubmit2;
    native->vk.vkQueueSubmit2 = fail_submit;
    auto failed = stream.submit(std::move(commands));
    native->vk.vkQueueSubmit2 = original;
    check(!failed, "failed queue submission was accepted");
    check(resource->layout == layout && same_history(resource->history, history),
          "failed queue submission committed resource state");
    require(stream.synchronize());
    native->vk.vkQueueSubmit2 = lost_submit;
    auto lost = stream.signal();
    native->vk.vkQueueSubmit2 = original;
    check(!lost && !stream.signal(), "device loss did not reject later submissions");
}
} // namespace
int main() {
    try {
        auto selected = tests::create_device("--vulkan");
        if (!selected) {
            std::cerr << selected.error().describe() << '\n';
            return selected.error().code == ErrorCode::backend_unavailable ? 77 : 1;
        }
        auto device = std::move(*selected);
        check_device_queues(device);
        compute_only_device();
        pipeline_binary_cache(device);
        released_shader_module(device);
        empty_texture_transfers(device);
        staging_padding(device);
        transfer_buffer_reuse(device);
        parameter_buffer_reuse(device);
        parameter_metadata_isolation(device);
        submission_context_reuse(device);
        concurrent_retirement(device);
        check(partial_groups(device) == partial_groups(interpreter::create_device()),
              "3D partial workgroups or multiple barriers differ from Interpreter");
        constants_and_layout(device);
        atomic_effects(device);
        read_only_dependencies(device);
        bounded_submission_cache(device);
        retirement_before_completion(device);
        rollback_and_reentrancy(device);
        pipeline_resource_limits(device);
        strict_float_controls(device);
        fixed_workgroup(device);
        auto native = std::dynamic_pointer_cast<vulkan::detail::VulkanDevice>(device.implementation())->native;
        require(require(device.default_stream()).synchronize());
        check(native->validation_errors == 0, "Vulkan validation errors were reported");
        submission_failures(device);
        std::cout << "Vulkan layout, barriers, atomics, rollback, callbacks and failure recovery passed\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
