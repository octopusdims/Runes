#include <runes/runtime/rhi/device_interface.hpp>

#include <algorithm>
#include <atomic>
#include <limits>
#include <optional>
#include <unordered_map>

namespace runes::detail {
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
std::expected<std::shared_ptr<Completion>, Error> StreamImpl::enqueue(CommandList commands, const DeviceImpl *owner) {
    commands.usages.clear();
    commands.usages.reserve(commands.commands.size());
    for (const auto &command : commands.commands) commands.usages.push_back(command_usages(command));
    const auto valid = owner ? validate_commands(commands, owner->device_id(), owner->capabilities())
                             : validate_immutable_writes(commands);
    if (!valid) return std::unexpected(valid.error());
    build_dependencies(commands);
    return enqueue_prepared(std::move(commands));
}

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
    try {
        if (auto valid = stream->validate_submission(); !valid) return fail(valid.error());
        std::lock_guard ordering_lock{stream->ordering_mutex};
        const bool explicit_wait = commands.commands.empty() && !commands.waits.empty();
        for (const auto &wait : stream->pending_waits)
            if (std::find(commands.waits.begin(), commands.waits.end(), wait) == commands.waits.end())
                commands.waits.push_back(wait);
        const auto waits = commands.waits;
        auto completion = stream->enqueue(std::move(commands), device.get());
        if (!completion) {
            return fail(completion.error());
        }
        if (explicit_wait)
            stream->pending_waits = waits;
        else
            stream->pending_waits.clear();
        attach(*completion);
        return completion;
    } catch (const std::exception &error) {
        return fail(Error{.code = ErrorCode::execution_failed, .message = error.what()});
    }
}

} // namespace runes::detail
