#include <runes/runtime.hpp>
#include <algorithm>

namespace runes {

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

void CommandEncoder::record(detail::RecordedCommand command) {
    _list.usages.emplace_back(detail::command_usages(command));
    _list.commands.emplace_back(std::move(command));
}

std::expected<void, Error> CommandEncoder::dispatch(BoundKernel kernel, DispatchSize size, ThreadgroupSize group) {
    if (_finished) {
        return std::unexpected(Error{.code = ErrorCode::invalid_control_flow,
                                     .message = "cannot record into an encoder after submission"});
    }
    if (!kernel._pipeline || !kernel._pipeline->function) {
        return std::unexpected(
            Error{.code = ErrorCode::invalid_binding, .message = "cannot dispatch an empty pipeline"});
    }
    if (size.x == 0u || size.y == 0u || size.z == 0u || group.x == 0u || group.y == 0u || group.z == 0u) {
        return std::unexpected(Error{.code = ErrorCode::invalid_binding,
                                     .message = "dispatch and threadgroup dimensions must be positive"});
    }
    if (kernel._pipeline->requires_full_threadgroups.load(std::memory_order_relaxed) &&
        (size.x % group.x || size.y % group.y || size.z % group.z)) {
        return std::unexpected(Error{
            .code = ErrorCode::invalid_binding,
            .message =
                "kernels with nested barriers or subgroup collectives require full threadgroups; pad the dispatch and mask data accesses"});
    }
    const auto dimensions = kernel._pipeline->function->dimensions;
    for (const auto &dot : kernel._pipeline->function->tile_dots) {
        if (group.x != dot.group_size || group.y != 1 || group.z != 1)
            return std::unexpected(
                Error{.code = ErrorCode::invalid_binding,
                      .message = "tile dot dispatch requires its recorded one-dimensional threadgroup size"});
    }
    if ((dimensions < 2u && (size.y != 1u || group.y != 1u)) || (dimensions < 3u && (size.z != 1u || group.z != 1u))) {
        return std::unexpected(Error{
            .code = ErrorCode::invalid_binding,
            .message = "dispatch dimensionality does not match the kernel entry",
        });
    }
    if (kernel._bindings.size() != kernel._pipeline->function->parameters.size()) {
        return std::unexpected(
            Error{.code = ErrorCode::invalid_binding, .message = "bound resource count does not match the kernel"});
    }
    for (std::size_t i = 0; i < kernel._bindings.size(); ++i) {
        const auto &binding = kernel._bindings[i];
        const auto &parameter = kernel._pipeline->function->parameters[i];
        if (binding.buffer && binding.buffer->is_immutable() && parameter.access != ir::Access::read)
            return std::unexpected(
                Error{.code = ErrorCode::invalid_binding, .message = "immutable buffers cannot be bound for writing"});
        if (binding.kind != parameter.kind) {
            return std::unexpected(
                Error{.code = ErrorCode::invalid_binding,
                      .message = "resource kind does not match kernel parameter " + std::to_string(i)});
        }
        if ((parameter.kind == ir::ParameterKind::buffer || parameter.kind == ir::ParameterKind::uniform) &&
            (!binding.buffer || binding.buffer->type != parameter.element_type)) {
            return std::unexpected(
                Error{.code = ErrorCode::invalid_binding,
                      .message = "buffer/uniform type does not match kernel parameter " + std::to_string(i)});
        }
        if (parameter.kind == ir::ParameterKind::texture &&
            (!binding.texture || binding.texture->type != parameter.element_type)) {
            return std::unexpected(
                Error{.code = ErrorCode::invalid_binding,
                      .message = "texture type does not match kernel parameter " + std::to_string(i)});
        }
        if (parameter.kind == ir::ParameterKind::texture &&
            (binding.texture->width == 0u || binding.texture->height == 0u)) {
            return std::unexpected(Error{
                .code = ErrorCode::invalid_binding,
                .message = "texture parameter " + std::to_string(i) + " has a zero-sized extent",
            });
        }
        if (parameter.kind == ir::ParameterKind::sampler && !binding.sampler) {
            return std::unexpected(Error{.code = ErrorCode::invalid_binding,
                                         .message = "empty sampler bound to kernel parameter " + std::to_string(i)});
        }
        if (parameter.kind == ir::ParameterKind::acceleration_structure &&
            (!binding.acceleration_structure ||
             binding.acceleration_structure->kind != detail::AccelerationStructureState::Kind::instances)) {
            return std::unexpected(Error{.code = ErrorCode::invalid_binding,
                                         .message = "kernel parameter " + std::to_string(i) +
                                                    " requires a nonempty instance acceleration structure"});
        }
    }
    record(detail::DispatchCommand{
        .pipeline = std::move(kernel._pipeline),
        .bindings = std::move(kernel._bindings),
        .dispatch = size,
        .threadgroup = group,
    });
    return {};
}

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

std::expected<Submission, Error> Device::submit(CommandEncoder encoder) const {
    auto stream = default_stream();
    if (!stream) {
        return std::unexpected(stream.error());
    }
    return stream->submit(std::move(encoder));
}

std::expected<Stream, Error> Device::create_stream() const {
    if (!_impl) {
        return std::unexpected(
            Error{.code = ErrorCode::backend_unavailable, .message = "cannot create a stream on an invalid device"});
    }
    auto stream = _impl->create_stream();
    if (!stream) {
        return std::unexpected(stream.error());
    }
    return Stream{_impl, std::move(*stream)};
}

std::expected<Stream, Error> Device::default_stream() const {
    if (!_impl) {
        return std::unexpected(Error{.code = ErrorCode::backend_unavailable, .message = "invalid device"});
    }
    auto stream = _impl->default_stream();
    if (!stream) {
        return std::unexpected(stream.error());
    }
    return Stream{_impl, std::move(*stream)};
}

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
