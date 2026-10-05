#pragma once
#include <runes/runtime/submission.hpp>
#include <stdexcept>

namespace runes::detail {
// Host producer. Device-created states include a native wait point so releasing
// the producer unblocks GPU commands as well as host consumers.
class CompletionSource {
    std::shared_ptr<Completion> _state{std::make_shared<Completion>()};
public:
    explicit CompletionSource(DeviceId device) { _state->device_id = device; }
    explicit CompletionSource(std::shared_ptr<Completion> state) : _state{std::move(state)} {
        if (!_state) throw std::invalid_argument("completion producer requires a completion state");
    }
    CompletionSource(const CompletionSource &) = delete;
    CompletionSource &operator=(const CompletionSource &) = delete;
    ~CompletionSource() {
        if (!_state->ready()) finish(std::unexpected(Error{.message = "completion producer released before finishing"}));
    }
    [[nodiscard]] Submission submission() const { return Submission{_state}; }
    void finish(std::expected<void, Error> result = {}) { _state->finish_from_host(std::move(result)); }
};
}
