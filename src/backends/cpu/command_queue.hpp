#pragma once
#include "thread_pool.hpp"
#include <runes/runtime/rhi/command.hpp>
#include <condition_variable>
#include <deque>
#include <thread>
namespace runes::cpu::detail {
class CommandQueue {
    struct Work {
        rhi::CommandList commands;
        std::shared_ptr<rhi::Completion> completion;
        std::chrono::steady_clock::time_point queued;
    };
    struct Queue {
        std::mutex mutex;
        std::condition_variable ready;
        std::deque<Work> work;
        bool stopped{};
    };
    DeviceId _device;
    std::shared_ptr<Queue> _queue{std::make_shared<Queue>()};
    std::thread _worker;

  public:
    CommandQueue(DeviceId, std::shared_ptr<ThreadPool>);
    ~CommandQueue();
    std::expected<std::shared_ptr<rhi::Completion>, Error> enqueue(rhi::CommandList);
};

} // namespace runes::cpu::detail
