#pragma once
#include "command_queue.hpp"
#include <runes/runtime/rhi/stream_interface.hpp>
namespace runes::cpu::detail {
class Stream final : public rhi::StreamImpl {
    CommandQueue _queue;

    std::expected<std::shared_ptr<rhi::Completion>, Error> enqueue_prepared(rhi::CommandList) override;

  public:
    Stream(DeviceId, std::shared_ptr<ThreadPool>);
};
} // namespace runes::cpu::detail
