#pragma once
#include "command_queue.hpp"
#include <runes/runtime/rhi/stream_interface.hpp>
namespace runes::cpu::internal {
class Stream final : public rhi::StreamImpl {
    CommandQueue _queue;

  public:
    Stream(DeviceId, std::shared_ptr<ThreadPool>);
    std::expected<std::shared_ptr<rhi::Completion>, Error> enqueue_prepared(rhi::CommandList) override;
};
} // namespace runes::cpu::internal
