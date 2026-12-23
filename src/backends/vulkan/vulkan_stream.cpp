#include "vulkan_device.hpp"
#include "vulkan_submission.hpp"
#include "vulkan_command_encoder.hpp"
#include "vulkan_stream.hpp"
#include <cmath>
#include <cstring>
#include <limits>

namespace runes::vulkan::detail {
namespace {
struct HostCompletion final : VulkanCompletion {
    std::atomic_bool signaled{false};
    void finish_from_host(std::expected<void, Error> result) override {
        if (signaled.exchange(true)) return;
        VkSemaphoreSignalInfo signal{VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO};
        signal.semaphore = timeline->semaphore;
        signal.value = value;
        auto &n = *timeline->native;
        if (n.vk.vkSignalSemaphore(n.device, &signal) != VK_SUCCESS) {
            n.lost = true;
            result = std::unexpected(error("failed to signal a host Vulkan completion"));
        }
        finish(std::move(result));
    }
};
std::optional<double> complete(const std::shared_ptr<NativeSubmission> &work) {
    auto &n = *work->native;
    auto &c = *work->completion;
    VkSemaphoreWaitInfo wait{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO};
    wait.semaphoreCount = 1;
    wait.pSemaphores = &c.timeline->semaphore;
    wait.pValues = &c.value;
    VkResult status = VK_TIMEOUT;
    while (status == VK_TIMEOUT && !n.lost.load()) status = n.vk.vkWaitSemaphores(n.device, &wait, 50'000'000);
    if (status != VK_SUCCESS || n.lost.load()) {
        n.lost = true;
        throw Failure{error("Vulkan completion failed or device was lost")};
    }
    for (auto &readback : work->readbacks) {
        check(vmaInvalidateAllocation(n.allocator, readback.staging->allocation, 0, VK_WHOLE_SIZE),
              "invalidate readback");
        std::memcpy(readback.result->bytes.data(), readback.staging->mapped, readback.result->bytes.size());
    }
    std::optional<double> gpu;
    if (work->context->queries) {
        const auto &ranges = work->commands.profile_ranges;
        auto &kernels = c.profile_data.kernels;
        const auto count = static_cast<std::uint32_t>(2 + 2 * (ranges.size() + kernels.size()));
        std::vector<std::uint64_t> stamps(count);
        if (n.vk.vkGetQueryPoolResults(n.device, work->context->queries, 0, count, count * sizeof(std::uint64_t),
                                       stamps.data(), 8, VK_QUERY_RESULT_64_BIT) == VK_SUCCESS) {
            const auto bits = n.families[n.family].timestampValidBits;
            const auto mask = bits == 64 ? ~std::uint64_t{0} : (std::uint64_t{1} << bits) - 1;
            const auto elapsed = [&](std::size_t i) {
                return static_cast<double>((stamps[i + 1] - stamps[i]) & mask) * n.properties.limits.timestampPeriod / 1e6;
            };
            if (const auto ms = elapsed(0); std::isfinite(ms) && ms > 0) gpu = ms;
            for (std::size_t i = 0; i < ranges.size(); ++i)
                c.profile_data.intervals.push_back({ranges[i].name, elapsed(2 + i * 2)});
            for (std::size_t i = 0; i < kernels.size(); ++i) {
                kernels[i].gpu_ms = elapsed(2 + 2 * (ranges.size() + i));
                kernels[i].timing_source = "vulkan_timestamp";
            }
        }
    }
    return gpu;
}
} // namespace

std::expected<std::shared_ptr<rhi::Completion>, Error> VulkanDevice::create_completion_source() {
    try {
        auto completion = std::make_shared<HostCompletion>();
        completion->device_id = device_id();
        completion->value = 1;
        completion->timeline = std::make_shared<Timeline>();
        completion->timeline->native = native;
        VkSemaphoreTypeCreateInfo type{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO};
        type.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
        VkSemaphoreCreateInfo create{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        create.pNext = &type;
        check(native->vk.vkCreateSemaphore(native->device, &create, nullptr, &completion->timeline->semaphore),
              "create host completion timeline");
        return completion;
    } catch (const Failure &failure) {
        return std::unexpected(failure.error);
    }
}

VulkanStream::VulkanStream(std::shared_ptr<NativeDevice> native, DeviceId device)
    : rhi::StreamImpl{device}, _native{std::move(native)} {
    _timeline = std::make_shared<Timeline>();
    _timeline->native = _native;
    VkSemaphoreTypeCreateInfo type{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO};
    type.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
    VkSemaphoreCreateInfo create{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    create.pNext = &type;
    check(_native->vk.vkCreateSemaphore(_native->device, &create, nullptr, &_timeline->semaphore),
          "create stream timeline");
    _worker = std::thread{[queue = _queue] {
        for (;;) {
            std::shared_ptr<NativeSubmission> work;
            {
                std::unique_lock lock{queue->mutex};
                queue->changed.wait(lock, [&] { return queue->stopping || !queue->pending.empty(); });
                if (queue->pending.empty()) return;
                work = std::move(queue->pending.front());
                queue->pending.pop_front();
            }
            auto completion = work->completion;
            std::optional<double> gpu;
            std::expected<void, Error> result;
            bool reusable = false;
            try {
                gpu = complete(work);
                work->context->reset();
                reusable = true;
                if (work->failure) result = std::unexpected(*work->failure);
            } catch (const Failure &e) {
                result = std::unexpected(e.error);
            } catch (const std::exception &e) {
                result = std::unexpected(error(e.what()));
            }
            // enqueue() can still hold a shared_ptr after releasing queue->mutex.
            // Retire explicitly instead of relying on the last owner's destructor.
            auto context = std::move(work->context);
            if (!reusable) context.reset();
            work->commands = {};
            work->readbacks.clear();
            work->retained.clear();
            work->after_submit.clear();
            if (context) {
                std::scoped_lock lock{queue->mutex};
                if (queue->idle_count < Queue::max_idle_contexts) {
                    queue->idle[queue->idle_count++] = std::move(context);
                }
            }
            // A saturated cache discards excess storage outside queue->mutex:
            // destruction takes submit_mutex, whose lock order is the reverse.
            context.reset();
            // No backend lock may be held while callbacks reenter the stream.
            completion->finish(std::move(result), gpu);
        }
    }};
}
VulkanStream::~VulkanStream() {
    {
        std::scoped_lock lock{_queue->mutex};
        _queue->stopping = true;
    }
    _queue->changed.notify_all();
    if (_worker.get_id() == std::this_thread::get_id())
        _worker.detach();
    else
        _worker.join();
}

std::expected<void, Error> VulkanStream::validate_submission() const {
#ifdef RUNES_ENABLE_NATIVE_INTEROP
    if (native_interop_callback_running())
        return std::unexpected(
            error("native interop callbacks cannot submit Runes work recursively", ErrorCode::invalid_control_flow));
#endif
    return {};
}

std::expected<std::shared_ptr<rhi::Completion>, Error> VulkanStream::enqueue_prepared(rhi::CommandList commands) {
    try {
        auto work = std::make_shared<NativeSubmission>();
        work->native = _native;
        work->commands = std::move(commands);
        work->completion = std::make_shared<VulkanCompletion>();
        auto &c = *work->completion;
        c.device_id = device_id();
        c.dependencies = work->commands.waits;
        work->commands.initialize_profile(c);
        c.timeline = _timeline;
        std::scoped_lock lock{_native->submit_mutex};
        if (_native->lost.load()) throw Failure{error("Vulkan device is lost")};
        if (_value == std::numeric_limits<std::uint64_t>::max()) throw Failure{error("Vulkan timeline exhausted")};
        {
            std::scoped_lock queue_lock{_queue->mutex};
            if (_queue->idle_count) work->context = std::move(_queue->idle[--_queue->idle_count]);
        }
        if (!work->context) {
            work->context = std::make_unique<SubmissionContext>(_native);
            work->context->initialize();
        }
        auto &context = *work->context;
        c.value = _value + 1;
        for (auto &dependency : c.dependencies) {
            auto point = std::dynamic_pointer_cast<VulkanCompletion>(dependency);
            if (!point || point->timeline->native != _native)
                throw Failure{error("foreign Vulkan event", ErrorCode::invalid_binding)};
            VkSemaphoreSubmitInfo wait{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
            wait.semaphore = point->timeline->semaphore;
            wait.value = point->value;
            wait.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
            auto found = std::find_if(work->waits.begin(), work->waits.end(),
                                      [&](auto &w) { return w.semaphore == wait.semaphore; });
            if (found == work->waits.end())
                work->waits.push_back(wait);
            else
                found->value = std::max(found->value, wait.value);
        }
        VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        check(_native->vk.vkBeginCommandBuffer(context.command_buffer, &begin), "begin command buffer");
        const auto &ranges = work->commands.profile_ranges;
        const auto &kernels = c.profile_data.kernels;
        if (ranges.size() + kernels.size() > (UINT32_MAX - 2u) / 2u)
            throw Failure{error("too many GPU intervals", ErrorCode::invalid_binding)};
        const auto query_count = static_cast<std::uint32_t>(2 + 2 * (ranges.size() + kernels.size()));
        context.reserve_queries(query_count);
        if (context.queries) {
            _native->vk.vkCmdResetQueryPool(context.command_buffer, context.queries, 0, query_count);
            _native->vk.vkCmdWriteTimestamp2(context.command_buffer, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
                                             context.queries, 0);
        }
        VulkanCommandEncoder encoder{*work};
        std::size_t next{}, dispatch{};
        const auto stamp = [&](std::size_t index) {
            _native->vk.vkCmdWriteTimestamp2(context.command_buffer, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                             context.queries, static_cast<std::uint32_t>(index));
        };
        for (std::size_t i = 0; i < work->commands.commands.size(); ++i) {
            if (context.queries && next < ranges.size() && ranges[next].first == i) stamp(2 + next * 2);
            const bool measure = dispatch < kernels.size() && kernels[dispatch].command_index == i;
            const auto query = 2 + 2 * (ranges.size() + dispatch);
            const bool label = measure && _native->begin_label && _native->end_label;
            if (label) {
                VkDebugUtilsLabelEXT marker{VK_STRUCTURE_TYPE_DEBUG_UTILS_LABEL_EXT};
                marker.pLabelName = kernels[dispatch].label.c_str();
                _native->begin_label(context.command_buffer, &marker);
            }
            if (measure && context.queries) stamp(query);
            encoder.encode(work->commands.commands[i], device_id());
            if (measure && context.queries) stamp(query + 1);
            if (label) _native->end_label(context.command_buffer);
            if (measure) ++dispatch;
            if (context.queries && next < ranges.size() && ranges[next].end == i + 1) {
                stamp(3 + next * 2);
                ++next;
            }
        }
        context.flush_parameters();
        if (context.queries)
            _native->vk.vkCmdWriteTimestamp2(context.command_buffer, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                             context.queries, 1);
        check(_native->vk.vkEndCommandBuffer(context.command_buffer), "end command buffer");
        VkSemaphoreSubmitInfo signal{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
        signal.semaphore = _timeline->semaphore;
        signal.value = c.value;
        signal.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        work->signals.push_back(signal);
        VkCommandBufferSubmitInfo command{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO};
        command.commandBuffer = context.command_buffer;
        VkSubmitInfo2 submit{VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
        submit.commandBufferInfoCount = 1;
        submit.pCommandBufferInfos = &command;
        submit.waitSemaphoreInfoCount = static_cast<unsigned>(work->waits.size());
        submit.pWaitSemaphoreInfos = work->waits.data();
        submit.signalSemaphoreInfoCount = static_cast<unsigned>(work->signals.size());
        submit.pSignalSemaphoreInfos = work->signals.data();
        // Allocate the worker queue node before native submission. Nothing may
        // throw away in-flight native resources after vkQueueSubmit2 succeeds.
        std::unique_lock queue_lock{_queue->mutex};
        _queue->pending.push_back(work);
        auto submitted = _native->vk.vkQueueSubmit2(_native->queues[_native->family], 1, &submit, VK_NULL_HANDLE);
        if (submitted != VK_SUCCESS) {
            _queue->pending.pop_back();
            if (submitted == VK_ERROR_DEVICE_LOST) _native->lost = true;
            check(submitted, "submit command buffer");
        }
        _value = c.value;
        encoder.commit();
        for (auto &present : work->after_submit) {
            try {
                present();
            } catch (const Failure &e) {
                work->failure = e.error;
            }
        }
        queue_lock.unlock();
        _queue->changed.notify_one();
        return work->completion;
    } catch (const Failure &f) {
        return std::unexpected(f.error);
    } catch (const std::exception &e) {
        return std::unexpected(error(e.what()));
    }
}
} // namespace runes::vulkan::detail
