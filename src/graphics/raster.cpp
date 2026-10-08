#include <runes/graphics.hpp>
#include <cmath>
#include <limits>

namespace runes::graphics {
namespace detail {
std::vector<runes::detail::ResourceUsage> draw_resource_usages(const DrawCommand &command) {
    std::vector<runes::detail::ResourceUsage> usages;
    auto add = [&](std::shared_ptr<runes::detail::ResourceState> resource, ir::Access access) {
        auto found =
            std::find_if(usages.begin(), usages.end(), [&](const auto &other) { return other.resource == resource; });
        if (found == usages.end()) {
            usages.push_back({std::move(resource), access, runes::detail::PipelineStage::graphics});
        } else if (found->access != access) {
            found->access = ir::Access::read_write;
        }
    };
    add(command.vertices->storage, ir::Access::read);
    add(command.indices->storage, ir::Access::read);
    add(command.color, ir::Access::write);
    if (command.depth) {
        add(command.depth->storage, ir::Access::write);
    }
    auto stage = [&](const ir::Function &function, const auto &bindings) {
        for (std::size_t i = 0; i < bindings.size(); ++i) {
            const auto &b = bindings[i];
            auto access = function.parameters[i].access;
            if (b.buffer) {
                add(b.buffer, access);
            }
            if (b.texture) {
                add(b.texture, access);
            }
            if (b.sampler) {
                add(b.sampler, ir::Access::read);
            }
        }
    };
    stage(*command.pipeline->vertex, command.vertex_resources);
    stage(*command.pipeline->fragment, command.fragment_resources);
    return usages;
}

} // namespace detail

namespace {

[[nodiscard]] std::expected<void, Error> validate_resources(const ir::Function &function,
                                                            const std::vector<runes::detail::ResourceBinding> &bindings,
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
        if (parameter.kind != binding.kind) {
            return std::unexpected(Error{
                .code = ErrorCode::invalid_binding,
                .message = std::string{stage} + " resource kind mismatch at slot " + std::to_string(i),
            });
        }
        if ((parameter.kind == ir::ParameterKind::buffer || parameter.kind == ir::ParameterKind::uniform) &&
            (!binding.buffer || binding.buffer->type != parameter.element_type)) {
            return std::unexpected(
                Error{.code = ErrorCode::invalid_binding, .message = std::string{stage} + " buffer type mismatch"});
        }
        if (parameter.kind == ir::ParameterKind::texture &&
            (!binding.texture || binding.texture->type != parameter.element_type)) {
            return std::unexpected(
                Error{.code = ErrorCode::invalid_binding, .message = std::string{stage} + " texture type mismatch"});
        }
        if (parameter.kind == ir::ParameterKind::sampler && !binding.sampler) {
            return std::unexpected(
                Error{.code = ErrorCode::invalid_binding, .message = std::string{stage} + " sampler is empty"});
        }
    }
    return {};
}

} // namespace

std::expected<void, Error> RenderEncoder::begin_pass(RenderTarget &target, RenderPassDesc descriptor,
                                                     DepthTarget *depth) {
    if (_finished) {
        return std::unexpected(
            Error{.code = ErrorCode::invalid_control_flow, .message = "render encoder was already submitted"});
    }
    if (_target != nullptr) {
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
    _target = &target;
    _depth = depth;
    _pass = descriptor;
    _viewport = Viewport{.width = static_cast<double>(target.width()), .height = static_cast<double>(target.height())};
    _scissor = ScissorRect{.width = target.width(), .height = target.height()};
    _first_in_pass = true;
    return {};
}

std::expected<void, Error> RenderEncoder::set_viewport(Viewport viewport) {
    if (_target == nullptr) {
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
    if (_target == nullptr) {
        return std::unexpected(
            Error{.code = ErrorCode::invalid_control_flow, .message = "set_scissor requires an active render pass"});
    }
    if (scissor.width == 0u || scissor.height == 0u ||
        static_cast<std::uint64_t>(scissor.x) + scissor.width > _target->width() ||
        static_cast<std::uint64_t>(scissor.y) + scissor.height > _target->height()) {
        return std::unexpected(
            Error{.code = ErrorCode::invalid_binding, .message = "scissor rectangle exceeds the render target"});
    }
    _scissor = scissor;
    return {};
}

std::expected<void, Error> RenderEncoder::draw_indexed(BoundDraw draw, std::uint32_t index_count,
                                                       std::uint32_t first_index, std::uint32_t instance_count) {
    if (_target == nullptr) {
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
        const auto index_size =
            draw._indices->type == detail::IndexType::u16 ? sizeof(std::uint16_t) : sizeof(std::uint32_t);
        for (std::size_t i = 0; i < index_count; ++i) {
            std::uint32_t vertex_index = 0u;
            const auto byte_offset = (static_cast<std::size_t>(first_index) + i) * index_size;
            if (draw._indices->type == detail::IndexType::u16) {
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
    if (draw._pipeline->descriptor.depth.enabled && _depth == nullptr) {
        return std::unexpected(Error{.code = ErrorCode::invalid_control_flow,
                                     .message = "depth-enabled pipeline requires a depth target"});
    }
    if (auto valid = validate_resources(*draw._pipeline->vertex, draw._vertex_resources, "vertex"); !valid) {
        return valid;
    }
    if (auto valid = validate_resources(*draw._pipeline->fragment, draw._fragment_resources, "fragment"); !valid) {
        return valid;
    }
    auto color_binding = _target->_texture.binding();
    const auto aliases_color_target = [&](const auto &bindings) {
        return std::any_of(bindings.begin(), bindings.end(), [&](const auto &binding) {
            return binding.texture != nullptr && binding.texture == color_binding.texture;
        });
    };
    if (aliases_color_target(draw._vertex_resources) || aliases_color_target(draw._fragment_resources)) {
        return std::unexpected(Error{
            .code = ErrorCode::invalid_control_flow,
            .message = "an active color attachment cannot also be a shader texture resource",
        });
    }
    _commands.emplace_back(detail::DrawCommand{
        .pipeline = std::move(draw._pipeline),
        .vertices = std::move(draw._vertices),
        .indices = std::move(draw._indices),
        .vertex_resources = std::move(draw._vertex_resources),
        .fragment_resources = std::move(draw._fragment_resources),
        .color = std::move(color_binding.texture),
        .depth = _depth == nullptr ? nullptr : _depth->_state,
        .pass = _pass,
        .viewport = _viewport,
        .scissor = _scissor,
        .index_count = index_count,
        .first_index = first_index,
        .instance_count = instance_count,
        .first_in_pass = _first_in_pass,
    });
    _usages.push_back(detail::draw_resource_usages(_commands.back()));
    _first_in_pass = false;
    return {};
}

std::expected<void, Error> RenderEncoder::end_pass() {
    if (_target == nullptr) {
        return std::unexpected(Error{.code = ErrorCode::invalid_control_flow, .message = "no render pass is active"});
    }
    _target = nullptr;
    _depth = nullptr;
    return {};
}

std::expected<void, Error> Device::append(CommandEncoder &commands, RenderEncoder encoder) const {
    if (!_impl) {
        return std::unexpected(Error{.code = ErrorCode::backend_unavailable, .message = "invalid graphics device"});
    }
    if (encoder._target != nullptr || encoder._commands.empty() || encoder._finished) {
        return std::unexpected(Error{.code = ErrorCode::invalid_control_flow,
                                     .message = "render encoder must contain commands and have no active pass"});
    }
    std::vector<std::shared_ptr<runes::detail::ExtensionCommand>> encoded;
    for (auto &draw : encoder._commands) {
        auto command = _impl->encode(std::move(draw));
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
    auto extension = device.implementation()->extension(detail::GraphicsDeviceImpl::extension_name);
    if (!extension) {
        return std::unexpected(extension.error());
    }
    auto graphics = std::dynamic_pointer_cast<detail::GraphicsDeviceImpl>(*extension);
    if (!graphics || graphics->device() != device.implementation()) {
        return std::unexpected(Error{.code = ErrorCode::invalid_binding,
                                     .message = "raster extension does not belong to the requested device"});
    }
    return Device{std::move(graphics)};
}

} // namespace runes::graphics
