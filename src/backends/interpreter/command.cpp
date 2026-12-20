#include "command.hpp"
#include "resource.hpp"
#include "pipeline.hpp"
#include "dispatch.hpp"
#include <cstring>

namespace runes::interpreter::detail {

std::expected<void, Error> execute_command(const rhi::RecordedCommand &recorded) {
    return std::visit([](const auto &command) -> std::expected<void, Error> {
        using T = std::decay_t<decltype(command)>;
        if constexpr (std::same_as<T, rhi::DispatchCommand>) {
            auto *pipeline = dynamic_cast<InterpreterPipeline *>(command.pipeline.get());
            if (!pipeline || pipeline->backend != rhi::BackendKind::interpreter) {
                return std::unexpected(Error{.code = ErrorCode::invalid_binding,
                    .message = "pipeline belongs to a different backend"});
            }
            auto bindings = resolve_bindings(command.bindings);
            if (!bindings) return std::unexpected(bindings.error());
            return execute_dispatch({*pipeline->function, pipeline->program->lane_state, pipeline->program->segments, *bindings,
                                     command.dispatch, command.pipeline->block_size, pipeline->program->resumable,
                                     pipeline->trace.get()});
        } else if constexpr (std::same_as<T, rhi::BufferCopyCommand>) {
            auto target = storage(*command.target), source = storage(*command.source);
            if (!target) return std::unexpected(target.error());
            if (!source) return std::unexpected(source.error());
            const auto size = command.count * command.source->element_size;
            if (size == 0) { return {}; }
            auto copy = [&] {
                std::memmove((*target).data() + command.target_offset * command.target->element_size,
                             (*source).data() + command.source_offset * command.source->element_size, size);
            };
            if (command.source == command.target) {
                std::scoped_lock lock{command.source->mutex};
                copy();
            } else {
                std::scoped_lock lock{command.source->mutex, command.target->mutex};
                copy();
            }
        } else if constexpr (std::same_as<T, rhi::BufferUploadCommand> || std::same_as<T, rhi::TextureUploadCommand>) {
            std::size_t offset = 0;
            if constexpr (std::same_as<T, rhi::BufferUploadCommand>) {
                offset = command.offset;
            } else {
                offset = command.target->level_offset(command.level);
            }
            auto target = storage(*command.target);
            if (!target) return std::unexpected(target.error());
            std::scoped_lock lock{command.target->mutex};
            if (!command.data.empty()) {
                std::memcpy((*target).data() + offset,
                            command.data.data(), command.data.size());
            }
        } else if constexpr (std::same_as<T, rhi::BufferDownloadCommand> ||
                             std::same_as<T, rhi::TextureDownloadCommand>) {
            std::size_t offset = 0;
            if constexpr (std::same_as<T, rhi::BufferDownloadCommand>) {
                offset = command.offset;
            } else {
                offset = command.source->level_offset(command.level);
            }
            auto source = storage(*command.source);
            if (!source) return std::unexpected(source.error());
            std::scoped_lock lock{command.source->mutex};
            if (!command.result->bytes.empty()) {
                std::memcpy(command.result->bytes.data(),
                            (*source).data() + offset, command.result->bytes.size());
            }
        } else {
            return std::unexpected(Error{.code = ErrorCode::unsupported,
                                         .message = "Interpreter does not support native extension commands"});
        }
        return {};
    }, recorded);
}

} // namespace runes::interpreter::detail
