#include <runes/runtime/submission.hpp>

namespace runes {
std::expected<void, Error> Submission::wait() const {
    if (!_state) {
        return std::unexpected(
            Error{.code = ErrorCode::execution_failed, .message = "cannot wait on an empty submission"});
    }
    return _state->wait();
}

std::expected<SubmissionProfile, Error> Submission::profile() const {
    if (!_state) {
        return std::unexpected(Error{.code = ErrorCode::invalid_binding, .message = "empty submission"});
    }
    return _state->profile();
}

std::expected<void, Error> Submission::on_complete(CompletionCallback callback) const {
    if (!_state || !callback) {
        return std::unexpected(Error{.code = ErrorCode::invalid_binding,
                                     .message = "completion requires a valid submission and callback"});
    }
    _state->on_complete(std::move(callback));
    return {};
}

namespace detail {
namespace {
Error invalid(std::string message) { return Error{.code = ErrorCode::invalid_binding, .message = std::move(message)}; }

} // namespace
std::expected<std::span<const std::byte>, Error> readback_result(const std::shared_ptr<ReadbackState> &state) {
    if (!state) {
        return std::unexpected(invalid("empty readback"));
    }
    std::shared_ptr<Completion> completion;
    {
        std::scoped_lock lock{state->mutex};
        completion = state->completion;
    }
    if (!completion) {
        return std::unexpected(invalid("readback has not been submitted"));
    }
    if (auto result = completion->wait(); !result) {
        return std::unexpected(result.error());
    }
    return std::span<const std::byte>{state->bytes};
}

} // namespace detail
} // namespace runes
