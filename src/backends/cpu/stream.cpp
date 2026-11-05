#include "stream.hpp"
namespace runes::cpu::internal {
Stream::Stream(DeviceId device, std::shared_ptr<ThreadPool> pool) : _queue(device, std::move(pool)) {}
std::expected<std::shared_ptr<rhi::Completion>, Error> Stream::enqueue_prepared(rhi::CommandList commands) {
    return _queue.enqueue(std::move(commands));
}
} // namespace runes::cpu::internal
