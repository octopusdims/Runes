#include <runes/runtime/rhi/device_interface.hpp>

#include <algorithm>
#include <atomic>
#include <limits>
#include <optional>
#include <unordered_map>

namespace runes::detail {
namespace {
std::atomic<DeviceId> next_device_id{1};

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

DeviceImpl::DeviceImpl() : _id{next_device_id.fetch_add(1)} {}

std::expected<std::shared_ptr<StreamImpl>, Error> DeviceImpl::default_stream() {
    std::scoped_lock lock{_stream_mutex};
    if (!_default_stream) {
        auto result = create_stream();
        if (!result) {
            return result;
        }
        _default_stream = std::move(*result);
    }
    return _default_stream;
}

std::vector<ResourceUsage> command_usages(const RecordedCommand &recorded) {
    std::vector<ResourceUsage> result;
    auto add = [&](std::shared_ptr<ResourceState> resource, ir::Access access,
                   PipelineStage stage = PipelineStage::transfer) {
        result.push_back({std::move(resource), access, stage});
    };
    std::visit(
        [&](const auto &command) {
            using T = std::decay_t<decltype(command)>;
            if constexpr (std::same_as<T, DispatchCommand>) {
                if (!command.pipeline || !command.pipeline->function) {
                    return;
                }
                for (std::size_t i = 0; i < command.bindings.size(); ++i) {
                    const auto &b = command.bindings[i];
                    auto access = i < command.pipeline->function->parameters.size()
                                      ? command.pipeline->function->parameters[i].access
                                      : ir::Access::read_write;
                    if (b.buffer) {
                        add(b.buffer, access, PipelineStage::compute);
                    }
                    if (b.texture) {
                        add(b.texture, access, PipelineStage::compute);
                    }
                    if (b.sampler) {
                        add(b.sampler, ir::Access::read, PipelineStage::compute);
                    }
                    if (b.acceleration_structure) {
                        add(b.acceleration_structure, ir::Access::read, PipelineStage::compute);
                        for (const auto &child : b.acceleration_structure->children)
                            add(child, ir::Access::read, PipelineStage::compute);
                    }
                }
            } else if constexpr (std::same_as<T, BufferCopyCommand>) {
                add(command.source, ir::Access::read);
                add(command.target, ir::Access::write);
            } else if constexpr (std::same_as<T, BufferUploadCommand> || std::same_as<T, TextureUploadCommand>) {
                add(command.target, ir::Access::write);
            } else if constexpr (std::same_as<T, BufferDownloadCommand> || std::same_as<T, TextureDownloadCommand>) {
                add(command.source, ir::Access::read);
            } else {
                if (command) {
                    result = command->resource_usages();
                }
            }
        },
        recorded);
    // Merge in first-use order: a read alias must not erase a write. Index
    // large sets of distinct resources; repeated aliases keep the cheap linear path.
    // Resource-usage benchmarks motivate this cutoff: avoid hash allocation for
    // small commands and dense aliases while bounding scans of distinct resources.
    constexpr std::size_t resource_index_threshold = 256;
    std::optional<std::unordered_map<const ResourceState *, std::size_t>> positions;
    std::size_t count = 0;
    for (std::size_t i = 0; i < result.size(); ++i) {
        if (!positions && count > resource_index_threshold) {
            auto &index = positions.emplace();
            index.reserve(count);
            for (std::size_t j = 0; j < count; ++j) index.emplace(result[j].resource.get(), j);
        }
        auto &usage = result[i];
        std::size_t position;
        if (positions) {
            position = positions->try_emplace(usage.resource.get(), count).first->second;
        } else {
            const auto end = result.begin() + count;
            position =
                std::find_if(result.begin(), end, [&](const auto &other) { return usage.resource == other.resource; }) -
                result.begin();
        }
        if (position == count) {
            if (i != count) result[count] = std::move(usage);
            ++count;
        } else if (result[position].access != usage.access) {
            result[position].access = ir::Access::read_write;
        }
    }
    result.resize(count);
    return result;
}

std::expected<void, Error> validate_immutable_writes(const CommandList &list) {
    const auto writable = [](const std::shared_ptr<BufferState> &buffer) { return buffer && buffer->is_immutable(); };
    for (std::size_t command_index = 0; command_index < list.commands.size(); ++command_index) {
        const auto &recorded = list.commands[command_index];
        if (const auto *dispatch = std::get_if<DispatchCommand>(&recorded); dispatch && dispatch->pipeline) {
            if (const auto requirements =
                    std::atomic_load_explicit(&dispatch->pipeline->immutable_bindings, std::memory_order_acquire)) {
                for (const auto &required : *requirements) {
                    if (required.parameter_index >= dispatch->bindings.size())
                        return std::unexpected(invalid("immutable specialization binding is missing"));
                    const auto &binding = dispatch->bindings[required.parameter_index];
                    const auto &buffer = binding.buffer;
                    if (binding.kind != ir::ParameterKind::buffer || !buffer || !buffer->is_immutable() ||
                        buffer->type != required.type || buffer->count != required.count ||
                        buffer->element_size != required.element_size)
                        return std::unexpected(invalid("dispatch binding does not satisfy immutable specialization"));
                    if (buffer != required.buffer &&
                        !std::equal(buffer->immutable_words().begin(), buffer->immutable_words().end(),
                                    required.buffer->immutable_words().begin(),
                                    required.buffer->immutable_words().end()))
                        return std::unexpected(
                            invalid("dispatch binding contents differ from immutable specialization"));
                }
            }
        }
        const bool forbidden = std::visit(
            [&](const auto &command) {
                using T = std::decay_t<decltype(command)>;
                if constexpr (std::same_as<T, BufferUploadCommand> || std::same_as<T, BufferCopyCommand>) {
                    return writable(command.target);
                } else if constexpr (std::same_as<T, DispatchCommand>) {
                    for (std::size_t i = 0; i < command.bindings.size(); ++i) {
                        if (writable(command.bindings[i].buffer) &&
                            (!command.pipeline || !command.pipeline->function ||
                             i >= command.pipeline->function->parameters.size() ||
                             command.pipeline->function->parameters[i].access != ir::Access::read))
                            return true;
                    }
                } else if constexpr (std::same_as<T, std::shared_ptr<ExtensionCommand>>) {
                    if (command)
                        for (const auto &use : list.usages.at(command_index))
                            if (use.access != ir::Access::read &&
                                writable(std::dynamic_pointer_cast<BufferState>(use.resource)))
                                return true;
                }
                return false;
            },
            recorded);
        if (forbidden) return std::unexpected(invalid("immutable buffer storage cannot be written"));
    }
    return {};
}

void build_dependencies(CommandList &list) {
    struct Use {
        std::size_t command;
        ir::Access access;
        PipelineStage stage;
    };
    struct History {
        std::optional<Use> writer;
        std::vector<Use> readers;
    };
    std::unordered_map<const ResourceState *, History> history;
    list.dependencies.clear();
    for (std::size_t i = 0; i < list.usages.size(); ++i) {
        for (const auto &usage : list.usages[i]) {
            auto &h = history[usage.resource.get()];
            auto depend = [&](Use before) {
                list.dependencies.push_back(
                    {before.command, i, usage.resource, before.access, usage.access, before.stage, usage.stage});
            };
            if (h.writer) {
                depend(*h.writer);
            }
            if (usage.access == ir::Access::read) {
                h.readers.push_back({i, usage.access, usage.stage});
            } else {
                for (auto reader : h.readers) {
                    depend(reader);
                }
                h.readers.clear();
                h.writer = Use{i, usage.access, usage.stage};
            }
        }
    }
}

std::expected<void, Error> validate_commands(const CommandList &list, DeviceId device, const DeviceCapabilities &caps) {
    if (auto valid = validate_immutable_writes(list); !valid) return valid;
    for (const auto &wait : list.waits) {
        if (!wait || wait->device_id != device) {
            return std::unexpected(invalid("event belongs to a different device"));
        }
    }
    for (const auto &usages : list.usages) {
        for (const auto &usage : usages) {
            if (!usage.resource || !usage.resource->owner || usage.resource->device_id != device) {
                return std::unexpected(invalid("resource belongs to a different device"));
            }
            if (const auto buffer = std::dynamic_pointer_cast<BufferState>(usage.resource);
                buffer && buffer->is_immutable() && usage.access != ir::Access::read)
                return std::unexpected(invalid("immutable buffer storage cannot be written"));
        }
    }
    for (const auto &recorded : list.commands) {
        auto result = std::visit(
            [&](const auto &command) -> std::expected<void, Error> {
                using T = std::decay_t<decltype(command)>;
                if constexpr (std::same_as<T, DispatchCommand>) {
                    if (!command.pipeline || command.pipeline->device_id != device || !command.pipeline->function) {
                        return std::unexpected(invalid("pipeline belongs to a different device"));
                    }
                    const auto &g = command.threadgroup;
                    for (const auto &dot : command.pipeline->function->tile_dots) {
                        if (g.x != dot.group_size || g.y != 1 || g.z != 1)
                            return std::unexpected(invalid("tile dot dispatch requires its recorded threadgroup size"));
                    }
                    if (g.x == 0 || g.y == 0 || g.z == 0 || g.x > caps.max_threadgroup_size_x ||
                        g.y > caps.max_threadgroup_size_y || g.z > caps.max_threadgroup_size_z ||
                        static_cast<std::uint64_t>(g.x) * g.y > caps.max_threads_per_threadgroup / g.z) {
                        return std::unexpected(invalid("threadgroup exceeds device limits"));
                    }
                    if (!caps.non_uniform_threadgroups &&
                        (command.dispatch.x % g.x || command.dispatch.y % g.y || command.dispatch.z % g.z)) {
                        return std::unexpected(invalid("device requires full threadgroups"));
                    }
                    if (command.pipeline->requires_full_threadgroups.load(std::memory_order_relaxed) &&
                        (command.dispatch.x % g.x || command.dispatch.y % g.y || command.dispatch.z % g.z)) {
                        return std::unexpected(
                            invalid("kernels with nested barriers or subgroup collectives require full threadgroups"));
                    }
                    std::size_t shared = 0;
                    for (const auto &a : command.pipeline->function->shared_allocations) {
                        const auto size = a.element_type.size_bytes();
                        if (size && a.count > (caps.max_shared_memory_bytes - shared) / size) {
                            return std::unexpected(invalid("kernel exceeds device shared memory limit"));
                        }
                        shared += size * a.count;
                    }
                    for (const auto &binding : command.bindings) {
                        if (binding.buffer && binding.buffer->count > std::numeric_limits<std::uint32_t>::max()) {
                            return std::unexpected(invalid("buffer count exceeds the 32-bit DSL address space"));
                        }
                    }
                } else if constexpr (std::same_as<T, BufferCopyCommand>) {
                    if (!command.source || !command.target ||
                        command.source->element_size != command.target->element_size ||
                        command.source->type != command.target->type || command.source_offset > command.source->count ||
                        command.count > command.source->count - command.source_offset ||
                        command.target_offset > command.target->count ||
                        command.count > command.target->count - command.target_offset) {
                        return std::unexpected(invalid("invalid buffer copy range or storage type"));
                    }
                    if (command.source == command.target && command.source_offset != command.target_offset &&
                        command.source_offset < command.target_offset + command.count &&
                        command.target_offset < command.source_offset + command.count) {
                        return std::unexpected(invalid("overlapping in-place buffer copy"));
                    }
                } else if constexpr (std::same_as<T, BufferUploadCommand>) {
                    if (!command.target || command.offset > command.target->size_bytes() ||
                        command.data.size() > command.target->size_bytes() - command.offset) {
                        return std::unexpected(invalid("buffer upload range is out of bounds"));
                    }
                } else if constexpr (std::same_as<T, BufferDownloadCommand>) {
                    if (!command.source || !command.result || command.offset > command.source->size_bytes() ||
                        command.result->bytes.size() > command.source->size_bytes() - command.offset) {
                        return std::unexpected(invalid("buffer download range is out of bounds"));
                    }
                } else if constexpr (std::same_as<T, TextureUploadCommand>) {
                    if (!command.target || command.data.size() != command.target->size_bytes() ||
                        command.target->format != TextureFormat::rgba32float) {
                        return std::unexpected(invalid("texture upload does not match storage"));
                    }
                } else if constexpr (std::same_as<T, TextureDownloadCommand>) {
                    if (!command.source || !command.result ||
                        command.result->bytes.size() != command.source->size_bytes() ||
                        command.source->format != TextureFormat::rgba32float) {
                        return std::unexpected(invalid("texture download does not match storage"));
                    }
                } else if constexpr (std::same_as<T, std::shared_ptr<ExtensionCommand>>) {
                    if (!command) {
                        return std::unexpected(invalid("empty extension command"));
                    }
                    return command->validate(device);
                }
                return {};
            },
            recorded);
        if (!result) {
            return result;
        }
    }
    return {};
}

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

namespace {
std::expected<void, Error> transfer(const std::shared_ptr<ResourceState> &resource, RecordedCommand command) {
    if (!resource || !resource->owner) {
        return std::unexpected(invalid("empty resource"));
    }
    auto stream = resource->owner->default_stream();
    if (!stream) {
        return std::unexpected(stream.error());
    }
    CommandList list;
    list.commands.push_back(std::move(command));
    auto completion = submit_commands(resource->owner, *stream, std::move(list));
    if (!completion) {
        return std::unexpected(completion.error());
    }
    return (*completion)->wait();
}
} // namespace

std::expected<void, Error> upload_buffer(const std::shared_ptr<BufferState> &state, std::span<const std::byte> data,
                                         std::size_t offset) {
    return upload_buffer(state, std::vector<std::byte>{data.begin(), data.end()}, offset);
}

std::expected<void, Error> upload_buffer(const std::shared_ptr<BufferState> &state, std::vector<std::byte> data,
                                         std::size_t offset) {
    return transfer(state, BufferUploadCommand{state, offset, std::move(data)});
}

std::expected<std::vector<std::byte>, Error> download_buffer(const std::shared_ptr<BufferState> &state,
                                                             std::size_t offset, std::size_t size) {
    auto result = std::make_shared<ReadbackState>();
    result->bytes.resize(size);
    if (auto status = transfer(state, BufferDownloadCommand{state, offset, result}); !status) {
        return std::unexpected(status.error());
    }
    return std::move(result->bytes);
}

std::expected<void, Error> upload_texture(const std::shared_ptr<TextureState> &state, std::span<const std::byte> data) {
    return transfer(state, TextureUploadCommand{state, {data.begin(), data.end()}});
}

std::expected<std::vector<std::byte>, Error> download_texture(const std::shared_ptr<TextureState> &state) {
    if (!state) {
        return std::unexpected(invalid("empty texture"));
    }
    auto result = std::make_shared<ReadbackState>();
    result->bytes.resize(state->size_bytes());
    if (auto status = transfer(state, TextureDownloadCommand{state, result}); !status) {
        return std::unexpected(status.error());
    }
    return std::move(result->bytes);
}

} // namespace runes::detail
