#include <runes/graphics.hpp>
#include <cmath>
#include <limits>

namespace runes::graphics {
std::vector<runes::rhi::ResourceUsage> draw_resource_usages(const DrawCommand &command) {
    std::vector<runes::rhi::ResourceUsage> usages;
    auto add = [&](std::shared_ptr<runes::rhi::ResourceState> resource, runes::ResourceAccess access) {
        auto found =
            std::find_if(usages.begin(), usages.end(), [&](const auto &other) { return other.resource == resource; });
        if (found == usages.end()) {
            usages.push_back({std::move(resource), access, runes::rhi::PipelineStage::graphics});
        } else if (found->access != access) {
            found->access = runes::ResourceAccess::read_write;
        }
    };
    if (!command.pipeline || !command.pipeline->vertex || !command.pipeline->fragment ||
        !command.vertices || !command.indices) return usages;
    add(command.vertices->storage, runes::ResourceAccess::read);
    add(command.indices->storage, runes::ResourceAccess::read);
    auto stage = [&](const ir::Function &function, const auto &bindings) {
        for (std::size_t i = 0; i < bindings.size(); ++i) {
            const auto &b = bindings[i];
            auto access = i < function.parameters.size() ? function.parameters[i].access : ResourceAccess::read_write;
            if (b.buffer) {
                add(b.buffer, access);
            }
            if (b.texture) {
                if (b.texture->table.empty()) add(b.texture, access);
                for (const auto &image : b.texture->table) add(image, ResourceAccess::read);
            }
            if (b.sampler) {
                add(b.sampler, runes::ResourceAccess::read);
            }
        }
    };
    stage(*command.pipeline->vertex, command.vertex_resources);
    stage(*command.pipeline->fragment, command.fragment_resources);
    return usages;
}

std::vector<rhi::ResourceUsage> render_pass_resource_usages(const RenderPassCommand &command) {
    std::vector<rhi::ResourceUsage> usages;
    auto add = [&](rhi::ResourceUsage usage) {
        auto found = std::find_if(usages.begin(), usages.end(),
            [&](const auto &other) { return other.resource == usage.resource; });
        if (found == usages.end()) usages.push_back(std::move(usage));
        else if (found->access != usage.access) found->access = ResourceAccess::read_write;
    };
    add({command.color, ResourceAccess::write, rhi::PipelineStage::graphics});
    if (command.depth) add({command.depth->storage, ResourceAccess::write, rhi::PipelineStage::graphics});
    for (const auto &draw : command.draws)
        for (auto usage : draw_resource_usages(draw)) add(std::move(usage));
    return usages;
}

namespace {

[[nodiscard]] std::expected<void, Error> validate_resources(const ir::Function &function,
                                                            const std::vector<runes::rhi::ResourceBinding> &bindings,
                                                            std::string_view stage) {
    if (bindings.size() != function.parameters.size()) {
        return std::unexpected(Error{
            .code = ErrorCode::invalid_binding,
            .message = std::string{stage} + " resource count does not match its contract",
        });
    }
    for (std::size_t i = 0; i < bindings.size(); ++i) {
        const auto &parameter = function.parameters[i];
        const auto &binding = bindings[i];
        if (binding.buffer && binding.buffer->is_immutable() && parameter.access != ResourceAccess::read)
            return std::unexpected(Error{.code = ErrorCode::invalid_binding, .message = "immutable buffers cannot be bound for writing"});
        if (parameter.kind != binding.kind) {
            return std::unexpected(Error{
                .code = ErrorCode::invalid_binding,
                .message = std::string{stage} + " resource kind mismatch at slot " + std::to_string(i),
            });
        }
        if ((parameter.kind == runes::ParameterKind::buffer || parameter.kind == runes::ParameterKind::uniform) &&
            (!binding.buffer || binding.buffer->type != parameter.element_type)) {
            return std::unexpected(
                Error{.code = ErrorCode::invalid_binding, .message = std::string{stage} + " buffer type mismatch"});
        }
        if (parameter.kind == runes::ParameterKind::texture &&
            (!binding.texture || binding.texture->type != parameter.element_type ||
             binding.texture->table.size() != parameter.texture_count)) {
            return std::unexpected(
                Error{.code = ErrorCode::invalid_binding, .message = std::string{stage} + " texture type mismatch"});
        }
        if (parameter.kind == runes::ParameterKind::sampler && !binding.sampler) {
            return std::unexpected(
                Error{.code = ErrorCode::invalid_binding, .message = std::string{stage} + " sampler is empty"});
        }
    }
    return {};
}

std::expected<void, Error> validate_immutable_resources(const compiler::PreparedEntry &entry,
    std::span<const rhi::ResourceBinding> bindings) {
    for (const auto &fact : entry.immutable_buffers) {
        if (fact.parameter_index >= bindings.size())
            return std::unexpected(Error{.code = ErrorCode::invalid_binding, .message = "immutable specialization binding is missing"});
        const auto &binding = bindings[fact.parameter_index];
        const auto &buffer = binding.buffer;
        if (binding.kind != ParameterKind::buffer || !buffer || !buffer->is_immutable() ||
            !buffer->has_immutable_contents() || buffer->type != fact.type || buffer->count != fact.count ||
            !std::equal(buffer->immutable_words().begin(), buffer->immutable_words().end(), fact.words.begin(), fact.words.end()))
            return std::unexpected(Error{.code = ErrorCode::invalid_binding,
                .message = "render binding does not satisfy immutable specialization"});
    }
    return {};
}
} // namespace

std::expected<void, Error> validate_render_pass(const RenderPassCommand &command, DeviceId device) {
    if (!command.color || !command.color->width || !command.color->height ||
        command.color->format != rhi::TextureFormat::rgba32float ||
        (command.depth && (!command.depth->storage ||
            command.depth->storage->format != rhi::TextureFormat::depth32float ||
            command.depth->width != command.color->width || command.depth->height != command.color->height)))
        return std::unexpected(Error{.code = ErrorCode::invalid_binding, .message = "invalid render pass attachments"});
    for (const auto &draw : command.draws) {
        if (!draw.pipeline || draw.pipeline->device_id != device || !draw.pipeline->vertex ||
            !draw.pipeline->fragment || !draw.vertices || !draw.indices)
            return std::unexpected(Error{.code = ErrorCode::invalid_binding, .message = "invalid render pass draw"});
        if (auto valid = validate_resources(*draw.pipeline->vertex, draw.vertex_resources, "vertex"); !valid) return valid;
        if (auto valid = validate_resources(*draw.pipeline->fragment, draw.fragment_resources, "fragment"); !valid) return valid;
        if (auto valid = validate_immutable_resources(*draw.pipeline->prepared_vertex, draw.vertex_resources); !valid) return valid;
        if (auto valid = validate_immutable_resources(*draw.pipeline->prepared_fragment, draw.fragment_resources); !valid) return valid;
    }
    for (const auto &usage : render_pass_resource_usages(command))
        if (!usage.resource || usage.resource->device_id != device)
            return std::unexpected(Error{.code = ErrorCode::invalid_binding,
                .message = "render pass resource belongs to a different device"});
    return {};
}

std::expected<void, Error> RenderEncoder::begin_pass(RenderTarget &target, RenderPassDesc descriptor,
                                                     DepthTarget *depth) {
    if (_active.has_value()) {
        return std::unexpected(
            Error{.code = ErrorCode::invalid_control_flow, .message = "a render pass is already active"});
    }
    if (target.width() == 0u || target.height() == 0u) {
        return std::unexpected(
            Error{.code = ErrorCode::invalid_binding, .message = "render target must have positive extent"});
    }
    if (depth != nullptr && (depth->width() != target.width() || depth->height() != target.height())) {
        return std::unexpected(
            Error{.code = ErrorCode::invalid_binding, .message = "depth and color target extents differ"});
    }
    if (!std::isfinite(descriptor.clear_depth) || descriptor.clear_depth < 0.f || descriptor.clear_depth > 1.f)
        return std::unexpected(Error{.code = ErrorCode::invalid_binding, .message = "clear depth must be in [0, 1]"});
    _active = RenderPassCommand{target._texture.binding().texture, depth ? depth->_state : nullptr, descriptor, {}};
    _active_usages.clear();
    _viewport = Viewport{.width = static_cast<double>(target.width()), .height = static_cast<double>(target.height())};
    _scissor = ScissorRect{.width = target.width(), .height = target.height()};
    return {};
}

std::expected<void, Error> RenderEncoder::set_viewport(Viewport viewport) {
    if (!_active) {
        return std::unexpected(
            Error{.code = ErrorCode::invalid_control_flow, .message = "set_viewport requires an active render pass"});
    }
    if (!std::isfinite(viewport.x) || !std::isfinite(viewport.y) || !std::isfinite(viewport.width) ||
        !std::isfinite(viewport.height) || !std::isfinite(viewport.near_depth) || !std::isfinite(viewport.far_depth) ||
        viewport.width <= 0.0 || viewport.height <= 0.0 || viewport.near_depth < 0.0 || viewport.far_depth > 1.0 ||
        viewport.near_depth > viewport.far_depth) {
        return std::unexpected(Error{.code = ErrorCode::invalid_binding, .message = "viewport is invalid"});
    }
    _viewport = viewport;
    return {};
}

std::expected<void, Error> RenderEncoder::set_scissor(ScissorRect scissor) {
    if (!_active) {
        return std::unexpected(
            Error{.code = ErrorCode::invalid_control_flow, .message = "set_scissor requires an active render pass"});
    }
    if (scissor.width == 0u || scissor.height == 0u ||
        static_cast<std::uint64_t>(scissor.x) + scissor.width > _active->color->width ||
        static_cast<std::uint64_t>(scissor.y) + scissor.height > _active->color->height) {
        return std::unexpected(
            Error{.code = ErrorCode::invalid_binding, .message = "scissor rectangle exceeds the render target"});
    }
    _scissor = scissor;
    return {};
}

std::expected<void, Error> RenderEncoder::draw_indexed(BoundDraw draw, std::uint32_t index_count,
                                                       std::uint32_t first_index, std::uint32_t instance_count) {
    if (!_active) {
        return std::unexpected(
            Error{.code = ErrorCode::invalid_control_flow, .message = "draw requires an active render pass"});
    }
    if (!draw._pipeline || !draw._vertices || !draw._indices) {
        return std::unexpected(
            Error{.code = ErrorCode::invalid_binding, .message = "draw has an empty pipeline or geometry buffer"});
    }
    if (index_count == 0u || instance_count == 0u ||
        static_cast<std::uint64_t>(first_index) + index_count > draw._indices->count) {
        return std::unexpected(Error{.code = ErrorCode::out_of_bounds, .message = "indexed draw range is invalid"});
    }
    // Index buffers are immutable. Their maximum validates every subrange at once
    // when the entire buffer fits; otherwise inspect only the requested subrange.
    if (draw._indices->max_index >= draw._vertices->count) {
        const auto index_size = draw._indices->type == IndexType::u16 ? sizeof(std::uint16_t) : sizeof(std::uint32_t);
        for (std::size_t i = 0; i < index_count; ++i) {
            std::uint32_t vertex_index = 0u;
            const auto byte_offset = (static_cast<std::size_t>(first_index) + i) * index_size;
            if (draw._indices->type == IndexType::u16) {
                std::uint16_t value = 0u;
                std::memcpy(&value, draw._indices->bytes.data() + byte_offset, sizeof(value));
                vertex_index = value;
            } else {
                std::memcpy(&vertex_index, draw._indices->bytes.data() + byte_offset, sizeof(vertex_index));
            }
            if (vertex_index >= draw._vertices->count) {
                return std::unexpected(Error{
                    .code = ErrorCode::out_of_bounds,
                    .message = "index buffer references a vertex outside the vertex buffer",
                });
            }
        }
    }
    if (draw._pipeline->descriptor.depth.enabled && !_active->depth) {
        return std::unexpected(Error{.code = ErrorCode::invalid_control_flow,
                                     .message = "depth-enabled pipeline requires a depth target"});
    }
    if (auto valid = validate_resources(*draw._pipeline->vertex, draw._vertex_resources, "vertex"); !valid) {
        return valid;
    }
    if (auto valid = validate_resources(*draw._pipeline->fragment, draw._fragment_resources, "fragment"); !valid) {
        return valid;
    }
    const auto table_alias = [&](const auto &stage) {
        for (const auto &binding : stage) {
            if (!binding.texture || binding.texture->table.empty()) continue;
            const auto writes = [&](const auto &bindings, const ir::Function &function) {
                for (std::size_t i = 0; i < bindings.size(); ++i)
                    if (bindings[i].texture && function.parameters[i].access != ResourceAccess::read &&
                        std::ranges::find(binding.texture->table, bindings[i].texture) != binding.texture->table.end())
                        return true;
                return false;
            };
            if (writes(draw._vertex_resources, *draw._pipeline->vertex) ||
                writes(draw._fragment_resources, *draw._pipeline->fragment)) return true;
        }
        return false;
    };
    if (table_alias(draw._vertex_resources) || table_alias(draw._fragment_resources))
        return std::unexpected(Error{.code = ErrorCode::invalid_binding,
                                     .message = "texture table aliases a writable texture in the same draw"});
    const auto aliases_color_target = [&](const auto &bindings) {
        return std::any_of(bindings.begin(), bindings.end(), [&](const auto &binding) {
            const auto aliases = [&](const auto &t) {
                return t == _active->color || (_active->depth && t == _active->depth->storage);
            };
            return binding.texture && (aliases(binding.texture) ||
                std::any_of(binding.texture->table.begin(), binding.texture->table.end(), aliases));
        });
    };
    if (aliases_color_target(draw._vertex_resources) || aliases_color_target(draw._fragment_resources)) {
        return std::unexpected(Error{
            .code = ErrorCode::invalid_control_flow,
            .message = "an active attachment cannot also be a shader texture resource",
        });
    }
    DrawCommand command{
        .pipeline = std::move(draw._pipeline),
        .vertices = std::move(draw._vertices),
        .indices = std::move(draw._indices),
        .vertex_resources = std::move(draw._vertex_resources),
        .fragment_resources = std::move(draw._fragment_resources),
        .viewport = _viewport,
        .scissor = _scissor,
        .index_count = index_count,
        .first_index = first_index,
        .instance_count = instance_count,
    };
    auto usages = draw_resource_usages(command);
    for (const auto &usage : usages) {
        auto prior = std::find_if(_active_usages.begin(), _active_usages.end(),
            [&](const auto &other) { return other.resource == usage.resource; });
        if (prior != _active_usages.end() &&
            (prior->access != ResourceAccess::read || usage.access != ResourceAccess::read))
            return std::unexpected(Error{.code = ErrorCode::invalid_control_flow,
                .message = "shader resource dependencies between draws require separate render passes"});
    }
    for (auto &usage : usages)
        if (std::none_of(_active_usages.begin(), _active_usages.end(),
            [&](const auto &other) { return other.resource == usage.resource; }))
            _active_usages.push_back(std::move(usage));
    _active->draws.push_back(std::move(command));
    return {};
}

std::expected<void, Error> RenderEncoder::end_pass() {
    if (!_active) {
        return std::unexpected(Error{.code = ErrorCode::invalid_control_flow, .message = "no render pass is active"});
    }
    if (_active->descriptor.clear || !_active->draws.empty()) _passes.push_back(std::move(*_active));
    _active.reset();
    _active_usages.clear();
    return {};
}

std::expected<void, Error> Device::append(CommandEncoder &commands, RenderEncoder encoder) const {
    if (!_impl) {
        return std::unexpected(Error{.code = ErrorCode::backend_unavailable, .message = "invalid graphics device"});
    }
    if (encoder._active.has_value()) {
        return std::unexpected(Error{.code = ErrorCode::invalid_control_flow,
                                     .message = "render encoder must have no active pass"});
    }
    std::vector<std::shared_ptr<runes::rhi::ExtensionCommand>> encoded;
    encoded.reserve(encoder._passes.size());
    for (auto &pass : encoder._passes) {
        if (auto valid = validate_render_pass(pass, compute_device().id()); !valid) return valid;
        auto command = _impl->encode(std::move(pass));
        if (!command) {
            return std::unexpected(command.error());
        }
        if (auto result = (*command)->validate(compute_device().id()); !result) {
            return result;
        }
        encoded.push_back(std::move(*command));
    }
    for (auto &command : encoded) {
        if (auto result = commands.append_extension(std::move(command)); !result) {
            return result;
        }
    }
    return {};
}

std::expected<Submission, Error> Device::submit(RenderEncoder encoder) const {
    auto stream = compute_device().default_stream();
    if (!stream) {
        return std::unexpected(stream.error());
    }
    return submit(*stream, std::move(encoder));
}

std::expected<Submission, Error> Device::submit(const Stream &stream, RenderEncoder encoder) const {
    if (stream.device_id() == 0 || stream.device_id() != compute_device().id()) {
        return std::unexpected(
            Error{.code = ErrorCode::invalid_binding, .message = "graphics stream belongs to a different device"});
    }
    CommandEncoder commands;
    if (auto result = append(commands, std::move(encoder)); !result) {
        return std::unexpected(result.error());
    }
    return stream.submit(std::move(commands));
}

std::expected<Device, Error> create_device(const runes::Device &device) {
    if (!device.valid()) {
        return std::unexpected(Error{.code = ErrorCode::backend_unavailable, .message = "invalid compute device"});
    }
    auto extension = device.implementation()->extension(GraphicsDeviceImpl::extension_name);
    if (!extension) {
        return std::unexpected(extension.error());
    }
    auto graphics = std::dynamic_pointer_cast<GraphicsDeviceImpl>(*extension);
    if (!graphics || graphics->device() != device.implementation()) {
        return std::unexpected(Error{.code = ErrorCode::invalid_binding,
                                     .message = "raster extension does not belong to the requested device"});
    }
    return Device{std::move(graphics)};
}

} // namespace runes::graphics
