#pragma once

#include <runes/runtime/rhi/command.hpp>
#include <mutex>

namespace runes::detail {

class StreamImpl {
  public:
    // Explicit waits also belong to the next command batch's error dependency
    // list. Queue order alone cannot propagate a failed wait to that batch.
    std::mutex ordering_mutex;
    std::vector<std::shared_ptr<Completion>> pending_waits;
    virtual ~StreamImpl() = default;
    // Reentrancy checks must run before the runtime acquires ordering_mutex.
    // Native encoding callbacks cannot recursively submit onto this stream.
    [[nodiscard]] virtual std::expected<void, Error> validate_submission() const { return {}; }
    // Must commit in calling order (serialized by the implementation), without a host wait.
    // Initialize Completion::dependencies from commands.waits before starting execution.
    [[nodiscard]] virtual std::expected<std::shared_ptr<Completion>, Error> enqueue(CommandList commands) = 0;
};

} // namespace runes::detail
