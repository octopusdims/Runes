#pragma once

#include <chrono>
#include <expected>
#include <memory>
#include <utility>

#include <runes/error.hpp>
#include <runes/runtime/event.hpp>

namespace runes {

namespace interop::detail { struct InteropAccess; }
namespace rhi { class CompletionSource; }

class Submission {
private:
  std::shared_ptr<rhi::Completion> _state;
  explicit Submission(std::shared_ptr<rhi::Completion> state) : _state{std::move(state)} {}
  friend class Device;
  friend class Stream;
  friend struct runes::interop::detail::InteropAccess;
  friend class rhi::CompletionSource;

public:
    Submission() = default;
    [[nodiscard]] bool valid() const noexcept { return static_cast<bool>(_state); }
    [[nodiscard]] bool ready() const { return _state && _state->ready(); }
    // Wait up to timeout, waking when completion is published. Like ready(), true
    // includes failed work; use wait() or profile() to inspect the result. Empty
    // handles return false immediately. Nonpositive timeouts only poll readiness.
    [[nodiscard]] bool wait_for(std::chrono::nanoseconds timeout) const {
        return _state && _state->wait_for(timeout);
    }
    [[nodiscard]] Event event() const { return Event{_state}; }
    [[nodiscard]] std::expected<void, Error> wait() const;
    [[nodiscard]] std::expected<SubmissionProfile, Error> profile() const;
    // May run inline if already complete, otherwise on a backend completion thread.
    // Callbacks must be short/non-blocking; UI work must be dispatched to the UI thread.
    // wait() guarantees work/readback completion, not that callbacks have returned.
    [[nodiscard]] std::expected<void, Error> on_complete(CompletionCallback callback) const;
};

} // namespace runes
