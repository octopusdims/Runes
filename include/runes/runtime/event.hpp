#pragma once

#include <memory>
#include <runes/runtime/rhi/completion.hpp>

namespace runes {

// An immutable completion point. Reusing an Event never changes what it waits for.
class Event {
    std::shared_ptr<detail::Completion> _state;
    explicit Event(std::shared_ptr<detail::Completion> state) : _state{std::move(state)} {}
    friend class Stream;
    friend class Submission;
    friend class CommandEncoder;

  public:
    Event() = default;
    [[nodiscard]] bool valid() const noexcept { return static_cast<bool>(_state); }
    [[nodiscard]] bool ready() const { return _state && _state->ready(); }
    [[nodiscard]] std::expected<void, Error> wait() const {
        if (!_state) {
            return std::unexpected(
                Error{.code = ErrorCode::invalid_binding, .message = "cannot wait on an empty event"});
        }
        return _state->wait();
    }
};

} // namespace runes
