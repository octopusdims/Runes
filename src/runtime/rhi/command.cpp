#include <runes/runtime/rhi/device_interface.hpp>
#include "dispatch_validation.hpp"
#include <runes/compiler.hpp>
#include <atomic>
#include <cstdlib>

#include <algorithm>
#include <limits>
#include <optional>
#include <unordered_map>

namespace runes {
bool kernel_profiling_enabled() noexcept {
    static const bool enabled = [] {
        const auto *value = std::getenv("RUNES_KERNEL_PROFILE");
        return value && std::string_view(value) == "1";
    }();
    return enabled;
}
} // namespace runes

namespace runes::detail {
std::expected<void, Error> validate_dispatch(const rhi::DispatchCommand &command) {
    const auto size = command.dispatch;
    if (!command.pipeline || !command.pipeline->function) {
        return std::unexpected(
            Error{.code = ErrorCode::invalid_binding, .message = "cannot dispatch an empty pipeline"});
    }
    const auto group = command.pipeline->block_size;
    if (size.x == 0u || size.y == 0u || size.z == 0u || group.x == 0u || group.y == 0u || group.z == 0u) {
        return std::unexpected(Error{.code = ErrorCode::invalid_binding,
                                     .message = "dispatch and threadgroup dimensions must be positive"});
    }
    if (command.pipeline->requires_full_threadgroups &&
        (size.x % group.x || size.y % group.y || size.z % group.z)) {
        return std::unexpected(Error{
            .code = ErrorCode::invalid_binding,
            .message =
                "kernels with nested barriers or subgroup collectives require full threadgroups; pad the dispatch and mask data accesses"});
    }
    const auto &function = *command.pipeline->function;
    const auto dimensions = function.dimensions;
    for (const auto &dot : function.tile_dots) {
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
    if (command.bindings.size() != function.parameters.size()) {
        return std::unexpected(
            Error{.code = ErrorCode::invalid_binding, .message = "bound resource count does not match the kernel"});
    }
    for (std::size_t i = 0; i < command.bindings.size(); ++i) {
        const auto &binding = command.bindings[i];
        const auto &parameter = function.parameters[i];
        if (binding.buffer && binding.buffer->is_immutable() && parameter.access != runes::ResourceAccess::read)
            return std::unexpected(
                Error{.code = ErrorCode::invalid_binding, .message = "immutable buffers cannot be bound for writing"});
        if (binding.kind != parameter.kind) {
            return std::unexpected(
                Error{.code = ErrorCode::invalid_binding,
                      .message = "resource kind does not match kernel parameter " + std::to_string(i)});
        }
        if (parameter.kind == runes::ParameterKind::value) {
            if (binding.buffer || binding.texture || binding.sampler || binding.acceleration_structure ||
                binding.value_type != parameter.element_type ||
                binding.value.size() != parameter.element_type.size_bytes())
                return std::unexpected(Error{.code = ErrorCode::invalid_binding,
                                             .message = "dispatch value does not match kernel parameter " +
                                                        std::to_string(i)});
        } else if (!binding.value.empty() || !binding.value_type.is_void()) {
            return std::unexpected(Error{.code = ErrorCode::invalid_binding,
                                         .message = "dispatch value supplied with a resource binding"});
        }
        if ((parameter.kind == runes::ParameterKind::buffer || parameter.kind == runes::ParameterKind::uniform) &&
            (!binding.buffer || binding.buffer->type != parameter.element_type)) {
            return std::unexpected(
                Error{.code = ErrorCode::invalid_binding,
                      .message = "buffer/uniform type does not match kernel parameter " + std::to_string(i)});
        }
        if (parameter.kind == runes::ParameterKind::texture &&
            (!binding.texture || binding.texture->type != parameter.element_type ||
             binding.texture->table.size() != parameter.texture_count)) {
            return std::unexpected(
                Error{.code = ErrorCode::invalid_binding,
                      .message = "texture type does not match kernel parameter " + std::to_string(i)});
        }
        if (parameter.kind == runes::ParameterKind::texture &&
            !parameter.texture_count && (binding.texture->width == 0u || binding.texture->height == 0u)) {
            return std::unexpected(Error{
                .code = ErrorCode::invalid_binding,
                .message = "texture parameter " + std::to_string(i) + " has a zero-sized extent",
            });
        }
        if (parameter.kind == runes::ParameterKind::sampler && !binding.sampler) {
            return std::unexpected(Error{.code = ErrorCode::invalid_binding,
                                         .message = "empty sampler bound to kernel parameter " + std::to_string(i)});
        }
        if (parameter.kind == runes::ParameterKind::acceleration_structure &&
            (!binding.acceleration_structure ||
             binding.acceleration_structure->kind != rhi::AccelerationStructureState::Kind::instances)) {
            return std::unexpected(Error{.code = ErrorCode::invalid_binding,
                                         .message = "kernel parameter " + std::to_string(i) +
                                                    " requires a nonempty instance acceleration structure"});
        }
        if (binding.texture && parameter.texture_count) {
            for (std::size_t other = 0; other < command.bindings.size(); ++other) {
                const auto &slot = command.bindings[other].texture;
                const auto access = other < command.pipeline->parameter_access.size()
                                      ? command.pipeline->parameter_access[other] : function.parameters[other].access;
                if (slot && access != ResourceAccess::read &&
                    std::ranges::find(binding.texture->table, slot) != binding.texture->table.end())
                    return std::unexpected(Error{.code = ErrorCode::invalid_binding,
                        .message = "texture table aliases a writable texture in the same dispatch"});
            }
        }
    }
    return {};
}
} // namespace runes::detail

namespace runes::rhi {
void CommandList::initialize_profile(Completion &completion) const {
    static std::atomic<std::uint64_t> sequence{};
    auto &out = completion.profile_data;
    out.dependency_count = dependencies.size();
    const bool detailed = kernel_profiling_enabled();
    const auto serial = detailed ? sequence.fetch_add(1, std::memory_order_relaxed) : 0;
    for (std::size_t i = 0; i < commands.size(); ++i) {
        auto *cmd = std::get_if<DispatchCommand>(&commands[i]);
        if (!cmd) continue;
        ++out.dispatch_count;
        if (!detailed) continue;
        const auto &pipeline = *cmd->pipeline;
        auto &k = out.kernels.emplace_back();
        k.kernel_id = pipeline.profile_id;
        const auto *run = std::getenv("RUNES_PROFILE_RUN");
        k.label = std::string{run && *run ? run : "Runes"} + "/s" + std::to_string(serial) +
                  "/d" + std::to_string(out.dispatch_count) + "/" + k.kernel_id;
        k.command_index = i;
        k.grid = cmd->dispatch;
        k.block = pipeline.block_size;
        const auto &metrics = pipeline.prepared->diagnostics.optimized;
        k.private_bytes = metrics.private_bytes;
        k.shared_bytes = metrics.shared_bytes;
        for (std::size_t p = 0; p < pipeline.parameter_access.size(); ++p) {
            if (pipeline.function->parameters[p].kind == ParameterKind::value) continue;
            const auto access = pipeline.parameter_access[p];
            k.read_bindings += access != ResourceAccess::write;
            k.write_bindings += access != ResourceAccess::read;
        }
    }
}

namespace {
Error invalid(std::string message) { return Error{.code = ErrorCode::invalid_binding, .message = std::move(message)}; }

} // namespace
std::vector<ResourceUsage> command_usages(const RecordedCommand &recorded) {
    std::vector<ResourceUsage> result;
    auto add = [&](std::shared_ptr<ResourceState> resource, runes::ResourceAccess access,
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
                    auto access = i < command.pipeline->parameter_access.size()
                                      ? command.pipeline->parameter_access[i]
                                      : runes::ResourceAccess::read_write;
                    if (b.buffer) {
                        add(b.buffer, access, PipelineStage::compute);
                    }
                    if (b.texture) {
                        if (b.texture->table.empty()) add(b.texture, access, PipelineStage::compute);
                        for (const auto &image : b.texture->table) add(image, ResourceAccess::read, PipelineStage::compute);
                    }
                    if (b.sampler) {
                        add(b.sampler, runes::ResourceAccess::read, PipelineStage::compute);
                    }
                    if (b.acceleration_structure) {
                        add(b.acceleration_structure, runes::ResourceAccess::read, PipelineStage::compute);
                        for (const auto &child : b.acceleration_structure->children)
                            add(child, runes::ResourceAccess::read, PipelineStage::compute);
                    }
                }
            } else if constexpr (std::same_as<T, BufferCopyCommand>) {
                add(command.source, runes::ResourceAccess::read);
                add(command.target, runes::ResourceAccess::write);
            } else if constexpr (std::same_as<T, BufferUploadCommand> || std::same_as<T, TextureUploadCommand>) {
                add(command.target, runes::ResourceAccess::write);
            } else if constexpr (std::same_as<T, BufferDownloadCommand> || std::same_as<T, TextureDownloadCommand>) {
                add(command.source, runes::ResourceAccess::read);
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
            result[position].access = runes::ResourceAccess::read_write;
        }
    }
    result.resize(count);
    return result;
}

namespace {
std::expected<void, Error> validate_immutable_bindings(const DispatchCommand &dispatch) {
    const auto &requirements = dispatch.pipeline->immutable_bindings;
    if (!requirements) return {};
    for (const auto &required : *requirements) {
        if (required.parameter_index >= dispatch.bindings.size())
            return std::unexpected(invalid("immutable specialization binding is missing"));
        const auto &binding = dispatch.bindings[required.parameter_index];
        const auto &buffer = binding.buffer;
        if (binding.kind != runes::ParameterKind::buffer || !buffer || !buffer->is_immutable() ||
            buffer->type != required.type || buffer->count != required.count ||
            buffer->element_size != required.element_size)
            return std::unexpected(invalid("dispatch binding does not satisfy immutable specialization"));
        if (!buffer->has_immutable_contents() ||
            !std::equal(buffer->immutable_words().begin(), buffer->immutable_words().end(),
                        required.words.begin(), required.words.end()))
            return std::unexpected(invalid("dispatch binding contents differ from immutable specialization"));
    }
    return {};
}
} // namespace

void build_dependencies(CommandList &list) {
    struct Use {
        std::size_t command;
        runes::ResourceAccess access;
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
            if (usage.access == runes::ResourceAccess::read) {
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
    for (const auto &wait : list.waits) {
        if (!wait || wait->device_id != device) {
            return std::unexpected(invalid("event belongs to a different device"));
        }
    }
    for (const auto &usages : list.usages) {
        for (const auto &usage : usages) {
            if (!usage.resource || !usage.resource->owner || usage.resource->device_id != device ||
                usage.resource->owner->device_id() != device) {
                return std::unexpected(invalid("resource belongs to a different device"));
            }
            if (const auto buffer = std::dynamic_pointer_cast<BufferState>(usage.resource);
                buffer && buffer->is_immutable() && usage.access != runes::ResourceAccess::read)
                return std::unexpected(invalid("immutable buffer storage cannot be written"));
        }
    }
    for (const auto &recorded : list.commands) {
        auto result = std::visit(
            [&](const auto &command) -> std::expected<void, Error> {
                using T = std::decay_t<decltype(command)>;
                if constexpr (std::same_as<T, DispatchCommand>) {
                    if (!command.pipeline || command.pipeline->device_id != device) {
                        return std::unexpected(invalid("pipeline belongs to a different device"));
                    }
                    if (auto valid = runes::detail::validate_dispatch(command); !valid) return valid;
                    const auto &g = command.pipeline->block_size;
                    if (g.x > caps.max_threadgroup_size_x || g.y > caps.max_threadgroup_size_y ||
                        g.z > caps.max_threadgroup_size_z ||
                        static_cast<std::uint64_t>(g.x) * g.y > caps.max_threads_per_threadgroup / g.z) {
                        return std::unexpected(invalid("threadgroup exceeds device limits"));
                    }
                    if (!caps.non_uniform_threadgroups &&
                        (command.dispatch.x % g.x || command.dispatch.y % g.y || command.dispatch.z % g.z)) {
                        return std::unexpected(invalid("device requires full threadgroups"));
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
                    return validate_immutable_bindings(command);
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
                    if (!command.target || command.level >= command.target->mip_count ||
                        command.data.size() != command.target->size_bytes(command.level) ||
                        command.target->format != TextureFormat::rgba32float) {
                        return std::unexpected(invalid("texture upload does not match storage"));
                    }
                } else if constexpr (std::same_as<T, TextureDownloadCommand>) {
                    if (!command.source || !command.result ||
                        command.level >= command.source->mip_count ||
                        command.result->bytes.size() != command.source->size_bytes(command.level) ||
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

} // namespace runes::rhi
