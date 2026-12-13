#include <runes/runtime/rhi/device_interface.hpp>

#include <algorithm>

namespace runes::rhi {
namespace {
Error invalid(std::string message) { return Error{.code = ErrorCode::invalid_binding, .message = std::move(message)}; }

std::vector<std::shared_ptr<ReadbackState>> readbacks(const CommandList &list) {
    std::vector<std::shared_ptr<ReadbackState>> result;
    for (const auto &command : list.commands) {
        if (const auto *download = std::get_if<BufferDownloadCommand>(&command)) {
            result.push_back(download->result);
        } else if (const auto *texture = std::get_if<TextureDownloadCommand>(&command)) {
            result.push_back(texture->result);
        }
    }
    return result;
}
} // namespace
std::expected<std::shared_ptr<Completion>, Error> submit_commands(const std::shared_ptr<DeviceImpl> &device,
                                                                  const std::shared_ptr<StreamImpl> &stream,
                                                                  CommandList commands) {
    const auto results = readbacks(commands);
    auto attach = [&](const std::shared_ptr<Completion> &completion) {
        for (const auto &state : results) {
            if (state) {
                std::scoped_lock lock{state->mutex};
                state->completion = completion;
            }
        }
    };
    auto fail = [&](Error error) -> std::expected<std::shared_ptr<Completion>, Error> {
        auto completion = std::make_shared<Completion>();
        completion->finish(std::unexpected(error));
        attach(completion);
        return std::unexpected(std::move(error));
    };
    if (!device || !stream) {
        return fail(invalid("cannot submit to an invalid stream"));
    }
    const auto device_id = device->device_id();
    if (stream->device_id() != device_id) {
        return fail(invalid("stream belongs to a different device"));
    }
    try {
        if (auto valid = stream->validate_submission(); !valid) return fail(valid.error());
        std::lock_guard ordering_lock{stream->_ordering_mutex};
        const bool explicit_wait = commands.commands.empty() && !commands.waits.empty();
        for (const auto &wait : stream->_pending_waits)
            if (std::find(commands.waits.begin(), commands.waits.end(), wait) == commands.waits.end())
                commands.waits.push_back(wait);

        std::size_t previous_end{};
        for (const auto &range : commands.profile_ranges) {
            if (range.first < previous_end || range.end <= range.first || range.end > commands.commands.size() ||
                range.name.empty())
                return fail(invalid("incomplete or overlapping GPU interval"));
            previous_end = range.end;
        }
        commands.usages.clear();
        commands.usages.reserve(commands.commands.size());
        for (const auto &command : commands.commands) commands.usages.push_back(command_usages(command));
        if (auto valid = validate_commands(commands, device_id, device->capabilities()); !valid)
            return fail(valid.error());
        build_dependencies(commands);

        std::vector<std::shared_ptr<Completion>> next_waits;
        if (explicit_wait) next_waits = commands.waits;
        auto completion = stream->enqueue_prepared(std::move(commands));
        if (!completion) {
            return fail(completion.error());
        }
        stream->_pending_waits = std::move(next_waits);
        attach(*completion);
        return completion;
    } catch (const std::exception &error) {
        return fail(Error{.code = ErrorCode::execution_failed, .message = error.what()});
    }
}

} // namespace runes::rhi
