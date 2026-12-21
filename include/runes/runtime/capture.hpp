#pragma once

#include <expected>
#include <span>
#include <stdexcept>
#include <vector>
#include <runes/dsl/recorder.hpp>
#include <runes/runtime/capture_binding.hpp>
#include <runes/runtime/rhi/resource.hpp>

namespace runes::detail {

inline void reject_host_access_during_recording(std::string_view resource,
                                                const std::source_location &where = std::source_location::current()) {
    if (dsl::detail::Recorder::try_current() != nullptr) {
        throw dsl::detail::BuildFailure{Error{
            .code = ErrorCode::invalid_binding,
            .message = "host " + std::string{resource} +
                       " access is unavailable during DSL recording; use resource-> for device operations",
            .location = SourceLocation::current(where),
        }};
    }
}

[[nodiscard]] inline std::uint32_t capture_parameter(const rhi::ResourceBinding &binding, runes::ParameterKind kind,
                                                     runes::Type type, runes::ResourceAccess access,
                                                     SourceLocation location) {
    auto &builder = dsl::detail::Recorder::current();
    std::shared_ptr<rhi::ResourceState> resource;
    if (binding.kind == kind) {
        switch (kind) {
        case runes::ParameterKind::value:
            break;
        case runes::ParameterKind::buffer:
        case runes::ParameterKind::uniform:
            if (binding.buffer && binding.buffer->type == type) {
                resource = binding.buffer;
            }
            break;
        case runes::ParameterKind::texture:
            if (binding.texture && binding.texture->type == type) {
                resource = binding.texture;
            }
            break;
        case runes::ParameterKind::sampler:
            resource = binding.sampler;
            break;
        case runes::ParameterKind::acceleration_structure:
            if (type.is_void() && binding.acceleration_structure &&
                binding.acceleration_structure->kind == rhi::AccelerationStructureState::Kind::instances) {
                resource = binding.acceleration_structure;
            }
            break;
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
    if (binding.buffer && binding.buffer->is_immutable() && access != runes::ResourceAccess::read)
        throw dsl::detail::BuildFailure{Error{.code = ErrorCode::invalid_binding,
                                              .message = "immutable buffers cannot be captured for writing",
                                              .location = std::move(location)}};
    return builder.capture_resource(kind, type, access, ResourceLease{std::move(resource), device_id},
                                    std::move(location));
}

[[nodiscard]] inline rhi::ResourceBinding captured_binding(const CaptureBinding &capture) {
    rhi::ResourceBinding binding{.kind = capture.descriptor.kind};
    switch (binding.kind) {
    case runes::ParameterKind::value:
        break;
    case runes::ParameterKind::buffer:
    case runes::ParameterKind::uniform:
        binding.buffer = std::dynamic_pointer_cast<rhi::BufferState>(capture.resource);
        break;
    case runes::ParameterKind::texture:
        binding.texture = std::dynamic_pointer_cast<rhi::TextureState>(capture.resource);
        break;
    case runes::ParameterKind::sampler:
        binding.sampler = std::dynamic_pointer_cast<rhi::SamplerState>(capture.resource);
        break;
    case runes::ParameterKind::acceleration_structure:
        binding.acceleration_structure = std::dynamic_pointer_cast<rhi::AccelerationStructureState>(capture.resource);
        break;
    }
    return binding;
}

[[nodiscard]] inline std::expected<void, Error> validate_captures(std::span<const CaptureBinding> captures,
                                                                  std::span<const Parameter> parameters,
                                                                  std::size_t explicit_count, DeviceId device_id) {
    if (parameters.size() != explicit_count + captures.size()) {
        return std::unexpected(
            Error{.code = ErrorCode::invalid_binding, .message = "captured resource layout does not match the entry"});
    }
    if (captures.empty()) return {};
    std::vector<bool> occupied(parameters.size(), false);
    for (const auto &capture : captures) {
        if (capture.parameter_index < explicit_count || capture.parameter_index >= occupied.size() ||
            occupied[capture.parameter_index]) {
            return std::unexpected(Error{.code = ErrorCode::invalid_binding,
                                         .message = "captured resource has an invalid parameter slot"});
        }
        occupied[capture.parameter_index] = true;
        if (!capture.resource || !capture.resource->owner || capture.device_id != device_id ||
            capture.resource->device_id != device_id) {
            return std::unexpected(Error{.code = ErrorCode::invalid_binding,
                                         .message = "captured resource belongs to a different device"});
        }
        const auto &parameter = parameters[capture.parameter_index];
        const auto binding = captured_binding(capture);
        if (binding.buffer && binding.buffer->is_immutable() && parameter.access != runes::ResourceAccess::read)
            return std::unexpected(Error{.code = ErrorCode::invalid_binding,
                                         .message = "immutable buffers cannot be captured for writing"});
        if (parameter.kind == ParameterKind::value || parameter.kind != capture.descriptor.kind ||
            parameter.element_type != capture.descriptor.element_type ||
            parameter.access != capture.descriptor.access ||
            ((parameter.kind == runes::ParameterKind::buffer || parameter.kind == runes::ParameterKind::uniform) &&
             (!binding.buffer || binding.buffer->type != parameter.element_type)) ||
            (parameter.kind == runes::ParameterKind::texture &&
             (!binding.texture || binding.texture->type != parameter.element_type)) ||
            (parameter.kind == runes::ParameterKind::sampler && !binding.sampler) ||
            (parameter.kind == runes::ParameterKind::acceleration_structure &&
             (!binding.acceleration_structure ||
              binding.acceleration_structure->kind != rhi::AccelerationStructureState::Kind::instances))) {
            return std::unexpected(Error{.code = ErrorCode::invalid_binding,
                                         .message = "captured resource type does not match its parameter"});
        }
    }
    return {};
}

[[nodiscard]] inline std::vector<rhi::ResourceBinding>
merge_captured_bindings(std::vector<rhi::ResourceBinding> explicit_bindings, std::span<const CaptureBinding> captures) {
    const auto explicit_count = explicit_bindings.size();
    explicit_bindings.resize(explicit_count + captures.size());
    for (const auto &capture : captures) {
        if (capture.parameter_index < explicit_count || capture.parameter_index >= explicit_bindings.size()) {
            throw std::logic_error{"invalid compiled capture layout"};
        }
        explicit_bindings[capture.parameter_index] = captured_binding(capture);
    }
    return explicit_bindings;
}

} // namespace runes::detail
