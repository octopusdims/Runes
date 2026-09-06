#pragma once

#include <runes/runtime/rhi/command.hpp>

namespace runes::detail {

class StreamImpl {
  public:
    virtual ~StreamImpl() = default;
    // Must commit in calling order (serialized by the implementation), without a host wait.
    // Initialize Completion::dependencies from commands.waits before starting execution.
    [[nodiscard]] virtual std::expected<std::shared_ptr<Completion>, Error> enqueue(CommandList commands) = 0;
};

} // namespace runes::detail
