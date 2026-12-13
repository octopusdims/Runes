#include <runes/runtime/command_encoder.hpp>
#include <runes/runtime/event.hpp>
#include "rhi/dispatch_validation.hpp"
#include <algorithm>

namespace runes {
std::expected<void, Error> CommandEncoder::begin_interval(std::string_view name) {
    auto &ranges = _list.profile_ranges;
    if (_finished || name.empty() || (!ranges.empty() && ranges.back().end == 0))
        return std::unexpected(Error{.code = ErrorCode::invalid_control_flow,
                                    .message = "GPU intervals require an open encoder, a name and no nesting"});
    ranges.push_back({std::string{name}, _list.commands.size()});
    return {};
}

std::expected<void, Error> CommandEncoder::end_interval() {
    auto &ranges = _list.profile_ranges;
    if (_finished || ranges.empty() || ranges.back().end || ranges.back().first == _list.commands.size())
        return std::unexpected(Error{.code = ErrorCode::invalid_control_flow,
                                    .message = "cannot close an empty or inactive GPU interval"});
    ranges.back().end = _list.commands.size();
    return {};
}

std::expected<void, Error> CommandEncoder::wait(const Event &event) {
    if (_finished) {
        return std::unexpected(Error{.code = ErrorCode::invalid_control_flow,
                                     .message = "cannot record into an encoder after submission"});
    }
    if (!event.valid()) {
        return std::unexpected(Error{.code = ErrorCode::invalid_binding, .message = "cannot record an empty event"});
    }
    if (std::find(_list.waits.begin(), _list.waits.end(), event._state) == _list.waits.end()) {
        _list.waits.push_back(event._state);
    }
    return {};
}

void CommandEncoder::record(rhi::RecordedCommand command) { _list.commands.emplace_back(std::move(command)); }

std::expected<void, Error> CommandEncoder::dispatch(BoundKernel kernel, DispatchSize size) {
    if (_finished) {
        return std::unexpected(Error{.code = ErrorCode::invalid_control_flow,
                                     .message = "cannot record into an encoder after submission"});
    }
    rhi::DispatchCommand command{
        .pipeline = std::move(kernel._pipeline),
        .bindings = std::move(kernel._bindings),
        .dispatch = size,
    };
    if (auto valid = detail::validate_dispatch(command); !valid) return valid;
    record(std::move(command));
    return {};
}

} // namespace runes
