#pragma once
#include <runes/runtime/submission.hpp>

namespace runes::detail {
// Host-backed completion producer for CPU adapters and controlled protocol
// tests. GPU adapters retain their native completion implementations.
class CompletionSource {
    std::shared_ptr<Completion> _state{std::make_shared<Completion>()};
public:
    explicit CompletionSource(DeviceId device) { _state->device_id = device; }
    ~CompletionSource() {
        if (!_state->ready()) _state->finish(std::unexpected(Error{.message = "completion producer released before finishing"}));
    }
    [[nodiscard]] Submission submission() const { return Submission{_state}; }
    void finish(std::expected<void, Error> result = {}) { _state->finish(std::move(result)); }
};
}
