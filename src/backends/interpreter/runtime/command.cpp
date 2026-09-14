#include "command.hpp"
#include "../execution/dispatch.hpp"
#include <cstring>

namespace runes::interpreter::internal {

std::expected<void, Error> execute_command(const detail::RecordedCommand &recorded) {
    return std::visit([](const auto &command) -> std::expected<void, Error> {
        using T = std::decay_t<decltype(command)>;
        if constexpr (std::same_as<T, detail::DispatchCommand>) {
            return execute_dispatch(command);
        } else if constexpr (std::same_as<T, detail::BufferCopyCommand>) {
            const auto size = command.count * command.source->element_size;
            if (size == 0) { return {}; }
            auto copy = [&] {
                std::memmove(command.target->host_bytes().data() + command.target_offset * command.target->element_size,
                             command.source->host_bytes().data() + command.source_offset * command.source->element_size, size);
            };
            if (command.source == command.target) {
                std::scoped_lock lock{command.source->mutex};
                copy();
            } else {
                std::scoped_lock lock{command.source->mutex, command.target->mutex};
                copy();
            }
        } else if constexpr (std::same_as<T, detail::BufferUploadCommand> ||
                             std::same_as<T, detail::TextureUploadCommand>) {
            std::size_t offset = 0;
            if constexpr (std::same_as<T, detail::BufferUploadCommand>) { offset = command.offset; }
            std::scoped_lock lock{command.target->mutex};
            if (!command.data.empty()) {
                std::memcpy(command.target->host_bytes().data() + offset,
                            command.data.data(), command.data.size());
            }
        } else if constexpr (std::same_as<T, detail::BufferDownloadCommand> ||
                             std::same_as<T, detail::TextureDownloadCommand>) {
            std::size_t offset = 0;
            if constexpr (std::same_as<T, detail::BufferDownloadCommand>) { offset = command.offset; }
            std::scoped_lock lock{command.source->mutex};
            if (!command.result->bytes.empty()) {
                std::memcpy(command.result->bytes.data(),
                            command.source->host_bytes().data() + offset, command.result->bytes.size());
            }
        } else {
            return std::unexpected(Error{.code = ErrorCode::unsupported,
                                         .message = "Interpreter does not support native extension commands"});
        }
        return {};
    }, recorded);
}

// One worker per CPU stream, not one thread per submission. The worker owns only its queue state.

} // namespace runes::interpreter::internal
