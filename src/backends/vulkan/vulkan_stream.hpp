#pragma once

#include "vulkan_submission.hpp"
#include <runes/runtime/rhi/stream_interface.hpp>
#include <array>
#include <condition_variable>
#include <deque>
#include <thread>

namespace runes::vulkan::detail {

class VulkanStream final : public rhi::StreamImpl {
    struct Queue {
        std::mutex mutex;
        std::condition_variable changed;
        std::deque<std::shared_ptr<NativeSubmission>> pending;
        // Bound idle storage after a burst; in-flight contexts remain owned by
        // their submissions. The worker keeps this state alive through detach.
        static constexpr std::size_t max_idle_contexts = 8;
        // Fixed storage keeps recycling allocation-free.
        std::array<std::unique_ptr<SubmissionContext>, max_idle_contexts> idle;
        std::size_t idle_count{};
        bool stopping{false};
    };
    std::shared_ptr<NativeDevice> _native;
    std::shared_ptr<Timeline> _timeline;
    std::shared_ptr<Queue> _queue{std::make_shared<Queue>()};
    std::thread _worker;
    DeviceId _device;
    std::uint64_t _value{0};

  public:
    VulkanStream(std::shared_ptr<NativeDevice> native, DeviceId device);
    ~VulkanStream() override;
    std::expected<void, Error> validate_submission() const override;
    std::expected<std::shared_ptr<rhi::Completion>, Error> enqueue_prepared(rhi::CommandList commands) override;
};

} // namespace runes::vulkan::detail
