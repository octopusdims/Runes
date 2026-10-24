#pragma once
#include "command_queue.hpp"
#include <runes/runtime/rhi/stream_interface.hpp>
namespace runes::cpu::internal {
class Stream final : public detail::StreamImpl {
    CommandQueue _queue;

  public:
    Stream(DeviceId, std::shared_ptr<ThreadPool>);
    std::expected<std::shared_ptr<detail::Completion>, Error> enqueue_prepared(detail::CommandList) override;
};
} // namespace runes::cpu::internal
