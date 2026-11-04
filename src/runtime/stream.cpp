#include <runes/runtime/stream.hpp>

namespace runes {
std::expected<Submission, Error> Stream::submit(CommandEncoder encoder) const {
    if (encoder._finished || encoder.empty()) {
        return std::unexpected(Error{.code = ErrorCode::invalid_control_flow,
                                     .message = "cannot submit an empty or finished command encoder"});
    }
    encoder._finished = true;
    auto completion = detail::submit_commands(_device, _impl, std::move(encoder._list));
    if (!completion) {
        return std::unexpected(completion.error());
    }
    return Submission{std::move(*completion)};
}

std::expected<Event, Error> Stream::signal() const {
    auto completion = detail::submit_commands(_device, _impl, {});
    if (!completion) {
        return std::unexpected(completion.error());
    }
    return Event{std::move(*completion)};
}

std::expected<Submission, Error> Stream::wait(const Event &event) const {
    if (!event.valid()) {
        return std::unexpected(Error{.code = ErrorCode::invalid_binding, .message = "cannot enqueue an empty event"});
    }
    detail::CommandList list;
    list.waits.push_back(event._state);
    auto completion = detail::submit_commands(_device, _impl, std::move(list));
    if (!completion) {
        return std::unexpected(completion.error());
    }
    return Submission{std::move(*completion)};
}

std::expected<void, Error> Stream::synchronize() const {
    auto event = signal();
    if (!event) {
        return std::unexpected(event.error());
    }
    return event->wait();
}

} // namespace runes
