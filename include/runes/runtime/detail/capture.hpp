#pragma once

#include <expected>
#include <span>
#include <stdexcept>
#include <vector>

#include <runes/dsl/resource.hpp>
#include <runes/ir/recorded_function.hpp>
#include <runes/runtime/rhi/resource.hpp>

namespace runes::detail {

[[nodiscard]] inline std::uint32_t capture_parameter(
    const ResourceBinding &binding, ir::ParameterKind kind, ir::Type type,
    ir::Access access, SourceLocation location) {
    auto &builder = dsl::detail::FunctionBuilder::current();
    std::shared_ptr<ResourceState> resource;
    if (binding.kind == kind) {
        switch (kind) {
            case ir::ParameterKind::buffer:
            case ir::ParameterKind::uniform:
                if (binding.buffer && binding.buffer->type == type) { resource = binding.buffer; }
                break;
            case ir::ParameterKind::texture:
                if (binding.texture && binding.texture->type == type) { resource = binding.texture; }
                break;
            case ir::ParameterKind::sampler: resource = binding.sampler; break;
        }
    }
    if (!resource || !resource->owner || resource->device_id == 0) {
        throw dsl::detail::BuildFailure{Error{
            .code = ErrorCode::invalid_binding,
            .message = "cannot capture an empty or incompatible runtime resource",
            .location = std::move(location),
        }};
    }
    const auto device_id = resource->device_id;
    return builder.capture_resource(kind, type, access, std::move(resource), device_id,
                                    std::move(location));
}

template<typename T, ir::Access Access>
[[nodiscard]] dsl::BufferArg<T, Access> capture_buffer(
    const ResourceBinding &binding, SourceLocation location = {}) {
    const auto parameter = capture_parameter(binding, ir::ParameterKind::buffer,
                                              ir::type_of<T>(), Access, std::move(location));
    return {dsl::detail::FunctionBuilder::current(), parameter, std::in_place};
}

template<typename T, ir::Access Access>
[[nodiscard]] dsl::TextureArg<T, Access> capture_texture(
    const ResourceBinding &binding, SourceLocation location = {}) {
    const auto parameter = capture_parameter(binding, ir::ParameterKind::texture,
                                              ir::type_of<T>(), Access, std::move(location));
    return {dsl::detail::FunctionBuilder::current(), parameter, std::in_place};
}

template<DslPrimitive T>
[[nodiscard]] dsl::Uniform<T> capture_uniform(
    const ResourceBinding &binding, SourceLocation location = {}) {
    const auto parameter = capture_parameter(binding, ir::ParameterKind::uniform,
                                              ir::type_of<T>(), ir::Access::read, std::move(location));
    return {dsl::detail::FunctionBuilder::current(), parameter, std::in_place};
}

[[nodiscard]] inline dsl::SamplerRef capture_sampler(
    const ResourceBinding &binding, SourceLocation location = {}) {
    const auto parameter = capture_parameter(binding, ir::ParameterKind::sampler,
                                              {}, ir::Access::read, std::move(location));
    return {dsl::detail::FunctionBuilder::current(), parameter, std::in_place};
}

// Registration happens at each operation, so read-only captures do not acquire
// write permissions merely because the runtime handle also supports writes.
template<typename T>
class CapturedBuffer {
    ResourceBinding _binding;

public:
    explicit CapturedBuffer(ResourceBinding binding) : _binding{std::move(binding)} {}
    [[nodiscard]] const CapturedBuffer *operator->() const noexcept { return this; }

    template<dsl::detail::ResourceIndexArgument I>
    [[nodiscard]] auto read(I &&index,
        const std::source_location &where = std::source_location::current()) const {
        auto proxy = capture_buffer<T, ir::Access::read>(_binding, SourceLocation::current(where));
        return proxy.read(std::forward<I>(index), where);
    }
    template<dsl::detail::ResourceIndexArgument I, typename V>
        requires(dsl::detail::is_dsl_value_v<V> || std::convertible_to<V, T>)
    void write(I &&index, V &&value,
        const std::source_location &where = std::source_location::current()) const {
        auto proxy = capture_buffer<T, ir::Access::write>(_binding, SourceLocation::current(where));
        proxy.write(std::forward<I>(index),
                    std::forward<V>(value), where);
    }
    template<dsl::detail::ResourceIndexArgument I, typename V>
        requires((std::same_as<T, std::uint32_t> || std::same_as<T, std::int32_t>) &&
                 (dsl::detail::is_dsl_value_v<V> || std::convertible_to<V, T>))
    [[nodiscard]] auto atomic_fetch_add(I &&index, V &&value,
        const std::source_location &where = std::source_location::current()) const {
        auto proxy = capture_buffer<T, ir::Access::read_write>(_binding, SourceLocation::current(where));
        return proxy.atomic_fetch_add(std::forward<I>(index),
                                       std::forward<V>(value), where);
    }
    [[nodiscard]] auto size(
        const std::source_location &where = std::source_location::current()) const {
        return capture_buffer<T, ir::Access::read>(_binding, SourceLocation::current(where)).size(where);
    }
};

template<typename T>
class CapturedTexture {
    ResourceBinding _binding;

public:
    explicit CapturedTexture(ResourceBinding binding) : _binding{std::move(binding)} {}
    [[nodiscard]] const CapturedTexture *operator->() const noexcept { return this; }

    template<dsl::detail::ResourceValueArgument<uint2> C>
    [[nodiscard]] auto read(C &&coordinate,
        const std::source_location &where = std::source_location::current()) const {
        auto proxy = capture_texture<T, ir::Access::read>(_binding, SourceLocation::current(where));
        return proxy.read(std::forward<C>(coordinate), where);
    }
    template<dsl::detail::ResourceValueArgument<uint2> C, typename V>
        requires(dsl::detail::is_dsl_value_v<V> || std::convertible_to<V, T>)
    void write(C &&coordinate, V &&value,
        const std::source_location &where = std::source_location::current()) const {
        auto proxy = capture_texture<T, ir::Access::write>(_binding, SourceLocation::current(where));
        proxy.write(std::forward<C>(coordinate),
                    std::forward<V>(value), where);
    }
    template<dsl::detail::ResourceValueArgument<float2> UV, typename L>
        requires(dsl::detail::is_dsl_value_v<L> || std::convertible_to<L, float>)
    [[nodiscard]] auto sample_level(const dsl::SamplerRef &sampler, UV &&uv, L &&lod,
        const std::source_location &where = std::source_location::current()) const {
        auto proxy = capture_texture<T, ir::Access::read>(_binding, SourceLocation::current(where));
        return proxy.sample_level(sampler, std::forward<UV>(uv),
                                   std::forward<L>(lod), where);
    }
    [[nodiscard]] auto size(
        const std::source_location &where = std::source_location::current()) const {
        return capture_texture<T, ir::Access::read>(_binding, SourceLocation::current(where)).size(where);
    }
};

template<DslPrimitive T>
class CapturedUniform {
    ResourceBinding _binding;

public:
    explicit CapturedUniform(ResourceBinding binding) : _binding{std::move(binding)} {}
    [[nodiscard]] const CapturedUniform *operator->() const noexcept { return this; }
    [[nodiscard]] auto value(
        const std::source_location &where = std::source_location::current()) const {
        return capture_uniform<T>(_binding, SourceLocation::current(where)).value(where);
    }
    [[nodiscard]] operator dsl::Expr<T>() const { return value(); }
};

[[nodiscard]] inline ResourceBinding captured_binding(const ir::CapturedResource &capture) {
    ResourceBinding binding{.kind = capture.descriptor.kind};
    switch (binding.kind) {
        case ir::ParameterKind::buffer:
        case ir::ParameterKind::uniform:
            binding.buffer = std::dynamic_pointer_cast<BufferState>(capture.resource);
            break;
        case ir::ParameterKind::texture:
            binding.texture = std::dynamic_pointer_cast<TextureState>(capture.resource);
            break;
        case ir::ParameterKind::sampler:
            binding.sampler = std::dynamic_pointer_cast<SamplerState>(capture.resource);
            break;
    }
    return binding;
}

[[nodiscard]] inline std::expected<void, Error> validate_captures(
    std::span<const ir::CapturedResource> captures, const ir::Function &function,
    std::size_t explicit_count, DeviceId device_id) {
    if (function.parameters.size() != explicit_count + captures.size()) {
        return std::unexpected(Error{.code = ErrorCode::invalid_binding,
                                     .message = "captured resource layout does not match the entry"});
    }
    std::vector<bool> occupied(function.parameters.size(), false);
    for (const auto &capture : captures) {
        if (capture.parameter_index < explicit_count ||
            capture.parameter_index >= occupied.size() || occupied[capture.parameter_index]) {
            return std::unexpected(Error{.code = ErrorCode::invalid_binding,
                                         .message = "captured resource has an invalid parameter slot"});
        }
        occupied[capture.parameter_index] = true;
        if (!capture.resource || !capture.resource->owner ||
            capture.device_id != device_id || capture.resource->device_id != device_id) {
            return std::unexpected(Error{.code = ErrorCode::invalid_binding,
                                         .message = "captured resource belongs to a different device"});
        }
        const auto &parameter = function.parameters[capture.parameter_index];
        const auto binding = captured_binding(capture);
        if (parameter.kind != capture.descriptor.kind ||
            parameter.element_type != capture.descriptor.element_type ||
            parameter.access != capture.descriptor.access ||
            ((parameter.kind == ir::ParameterKind::buffer || parameter.kind == ir::ParameterKind::uniform) &&
             (!binding.buffer || binding.buffer->type != parameter.element_type)) ||
            (parameter.kind == ir::ParameterKind::texture &&
             (!binding.texture || binding.texture->type != parameter.element_type)) ||
            (parameter.kind == ir::ParameterKind::sampler && !binding.sampler)) {
            return std::unexpected(Error{.code = ErrorCode::invalid_binding,
                                         .message = "captured resource type does not match its parameter"});
        }
    }
    return {};
}

[[nodiscard]] inline std::vector<ResourceBinding> merge_captured_bindings(
    std::vector<ResourceBinding> explicit_bindings,
    std::span<const ir::CapturedResource> captures) {
    const auto explicit_count = explicit_bindings.size();
    explicit_bindings.resize(explicit_count + captures.size());
    for (const auto &capture : captures) {
        if (capture.parameter_index < explicit_count ||
            capture.parameter_index >= explicit_bindings.size()) {
            throw std::logic_error{"invalid compiled capture layout"};
        }
        explicit_bindings[capture.parameter_index] = captured_binding(capture);
    }
    return explicit_bindings;
}

} // namespace runes::detail
