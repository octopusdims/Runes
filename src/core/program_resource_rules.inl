#pragma once

namespace runes::detail {

template <typename Function, typename Node, typename Statement>
bool
ProgramRules<Function, Node, Statement>::storage_has_fields(Type type) {
    if (!type.scalar_count()) return false;
    if (type.is_aggregate())
        for (std::size_t i = 0; i < type.aggregate->member_count(); ++i)
            if (!storage_has_fields(type_from_layout(type.aggregate->member_type(i)))) return false;
    return true;
}

template <typename Function, typename Node, typename Statement>
std::expected<void, Error>
ProgramRules<Function, Node, Statement>::validate_resource_metadata(const Function &f) {
    for (std::size_t i = 0; i < f.parameters.size(); ++i) {
        const auto &parameter = f.parameters[i];
        const auto opaque =
            parameter.kind == ParameterKind::sampler || parameter.kind == ParameterKind::acceleration_structure;
        if ((opaque && !parameter.element_type.is_void()) ||
            (!opaque && !valid_value_type(parameter.element_type))) {
            return std::unexpected(Error{.code = ErrorCode::type_mismatch,
                                         .message = "resource parameter has an invalid element type"});
        }
        if (!opaque && !storage_has_fields(parameter.element_type))
            return std::unexpected(Error{.code = ErrorCode::unsupported,
                                         .message = "device storage cannot contain empty tuple fields"});
        if (parameter.texture_count && (parameter.kind != ParameterKind::texture || parameter.access != ResourceAccess::read))
            return std::unexpected(Error{.code = ErrorCode::invalid_binding,
                                         .message = "a texture table must be a read-only texture parameter"});
        if (opaque && parameter.access != ResourceAccess::read) {
            return std::unexpected(Error{.code = ErrorCode::invalid_binding,
                                         .message = parameter.kind == ParameterKind::sampler
                                                        ? "sampler parameters are read-only"
                                                        : "acceleration structure parameters are read-only"});
        }
        if (parameter.kind == ParameterKind::uniform && parameter.access != ResourceAccess::read) {
            return std::unexpected(
                Error{.code = ErrorCode::invalid_binding, .message = "uniform parameters are read-only"});
        }
        if (parameter.kind == ParameterKind::value &&
            (parameter.access != ResourceAccess::read || f.entry != EntryKind::compute)) {
            return std::unexpected(Error{.code = ErrorCode::invalid_binding,
                                         .message = "dispatch values require read-only compute parameters"});
        }
        if (parameter.kind == ParameterKind::acceleration_structure && f.entry != EntryKind::compute) {
            return std::unexpected(Error{.code = ErrorCode::unsupported,
                                         .message = "acceleration structures currently require a compute entry"});
        }
        if (parameter.kind == ParameterKind::buffer && parameter.element_type.is_bool()) {
            return std::unexpected(
                Error{.code = ErrorCode::unsupported, .message = "bool buffers are deferred beyond v0.1"});
        }
        if (parameter.kind == ParameterKind::texture && parameter.element_type != type_of<float4>()) {
            return std::unexpected(
                Error{.code = ErrorCode::unsupported, .message = "v0.1 textures require float4 elements"});
        }
    }
    for (const auto &allocation : f.private_allocations) {
        if (allocation.count == 0u || !valid_value_type(allocation.element_type) ||
            !storage_has_fields(allocation.element_type)) {
            return std::unexpected(Error{.code = ErrorCode::invalid_program,
                                         .message = "private arrays require a type and positive size"});
        }
    }
    for (const auto &allocation : f.shared_allocations) {
        if (allocation.element_type.is_aggregate())
            return std::unexpected(
                Error{.code = ErrorCode::unsupported, .message = "shared arrays require primitive elements"});
        if (allocation.count == 0u || !valid_value_type(allocation.element_type) ||
            !storage_has_fields(allocation.element_type)) {
            return std::unexpected(Error{.code = ErrorCode::invalid_program,
                                         .message = "shared arrays require a type and positive size"});
        }
    }
    return {};
}

template <typename Function, typename Node, typename Statement>
std::expected<void, Error>
ProgramRules<Function, Node, Statement>::validate_node_resources(const Function &f, const Node &node) {
    auto require_parameter = [&](ParameterKind kind, ResourceAccess forbidden_access,
                                 std::string_view operation) -> std::expected<void, Error> {
        if (node.index >= f.parameters.size() || f.parameters[node.index].kind != kind ||
            f.parameters[node.index].access == forbidden_access) {
            return std::unexpected(Error{
                .code = ErrorCode::invalid_binding,
                .message = std::string{operation} + " violates its resource contract",
                .location = node.location,
                .node_id = node.id,
            });
        }
        return {};
    };
    switch (node.kind) {
    case NodeKind::trace_closest:
    case NodeKind::trace_occluded:
        if (f.entry != EntryKind::compute) {
            return std::unexpected(Error{.code = ErrorCode::unsupported,
                                         .message = "ray tracing currently requires a compute entry",
                                         .location = node.location,
                                         .node_id = node.id});
        }
        return require_parameter(ParameterKind::acceleration_structure, ResourceAccess::write, "ray trace");
    case NodeKind::buffer_size:
        if (node.index >= f.parameters.size() || f.parameters[node.index].kind != ParameterKind::buffer) {
            return std::unexpected(Error{.code = ErrorCode::invalid_binding,
                                         .message = "buffer size uses a non-buffer parameter",
                                         .location = node.location,
                                         .node_id = node.id});
        }
        break;
    case NodeKind::buffer_read:
        if (auto result = require_parameter(ParameterKind::buffer, ResourceAccess::write, "buffer read"); !result) {
            return result;
        }
        break;
    case NodeKind::uniform_read:
        if (node.index >= f.parameters.size() || (f.parameters[node.index].kind != ParameterKind::uniform &&
                                                  f.parameters[node.index].kind != ParameterKind::value)) {
            return std::unexpected(Error{.code = ErrorCode::invalid_binding,
                                         .message = "uniform read uses a non-uniform parameter",
                                         .location = node.location,
                                         .node_id = node.id});
        }
        break;
    case NodeKind::texture_size:
        if (node.index >= f.parameters.size() || f.parameters[node.index].kind != ParameterKind::texture ||
            f.parameters[node.index].texture_count) {
            return std::unexpected(Error{.code = ErrorCode::invalid_binding,
                                         .message = "texture size uses a non-texture parameter",
                                         .location = node.location,
                                         .node_id = node.id});
        }
        break;
    case NodeKind::texture_read:
    case NodeKind::texture_sample_level:
        if (auto result = require_parameter(ParameterKind::texture, ResourceAccess::write, "texture read");
            !result) {
            return result;
        }
        if (node.kind == NodeKind::texture_read && f.parameters[node.index].texture_count)
            return std::unexpected(Error{.code = ErrorCode::invalid_binding, .message = "use sample_level on a texture table",
                                         .location = node.location, .node_id = node.id});
        if (node.kind == NodeKind::texture_sample_level &&
            (node.immediate[0] >= f.parameters.size() ||
             f.parameters[node.immediate[0]].kind != ParameterKind::sampler)) {
            return std::unexpected(Error{.code = ErrorCode::invalid_binding,
                                         .message = "texture sample has no valid sampler",
                                         .location = node.location,
                                         .node_id = node.id});
        }
        break;
    case NodeKind::atomic_fetch_add:
        if (node.index >= f.parameters.size() || f.parameters[node.index].kind != ParameterKind::buffer ||
            f.parameters[node.index].access != ResourceAccess::read_write || !node.type.is_scalar() ||
            !(node.type.is_integer() || node.type.scalar == ScalarKind::f32)) {
            return std::unexpected(Error{
                .code = ErrorCode::invalid_binding,
                .message = "atomic operation requires a read-write i32/u32/f32 buffer",
                .location = node.location,
                .node_id = node.id,
            });
        }
        if (node.type.scalar == ScalarKind::f32 && f.entry != EntryKind::compute) {
            return std::unexpected(Error{
                .code = ErrorCode::unsupported,
                .message = "floating-point buffer atomic add is only supported in compute kernels",
                .location = node.location,
                .node_id = node.id,
            });
        }
        break;
    case NodeKind::private_read:
        if (node.index >= f.private_allocations.size()) {
            return std::unexpected(Error{.code = ErrorCode::invalid_program,
                                         .message = "private array read has an invalid allocation",
                                         .location = node.location,
                                         .node_id = node.id});
        }
        break;
    case NodeKind::shared_read:
        if (node.index >= f.shared_allocations.size()) {
            return std::unexpected(Error{.code = ErrorCode::invalid_program,
                                         .message = "shared read has an invalid allocation",
                                         .location = node.location,
                                         .node_id = node.id});
        }
        break;
    default:
        break;
    }
    return {};
}

template <typename Function, typename Node, typename Statement>
std::expected<void, Error>
ProgramRules<Function, Node, Statement>::validate_statement_resources(const Function &f, const Statement &stmt) {
    if (stmt.kind == StatementKind::buffer_write) {
        if (stmt.index >= f.parameters.size() || f.parameters[stmt.index].kind != ParameterKind::buffer ||
            f.parameters[stmt.index].access == ResourceAccess::read) {
            return std::unexpected(Error{.code = ErrorCode::invalid_binding,
                                         .message = "buffer write violates its resource contract",
                                         .location = stmt.location});
        }
    }
    if (stmt.kind == StatementKind::texture_write) {
        if (stmt.index >= f.parameters.size() || f.parameters[stmt.index].kind != ParameterKind::texture ||
            f.parameters[stmt.index].access == ResourceAccess::read) {
            return std::unexpected(Error{.code = ErrorCode::invalid_binding,
                                         .message = "texture write violates its resource contract",
                                         .location = stmt.location});
        }
    }
    if (stmt.kind == StatementKind::private_write && stmt.index >= f.private_allocations.size()) {
        return std::unexpected(Error{.code = ErrorCode::invalid_program,
                                     .message = "private array index is invalid",
                                     .location = stmt.location});
    }
    if (stmt.kind == StatementKind::shared_write && stmt.index >= f.shared_allocations.size()) {
        return std::unexpected(Error{.code = ErrorCode::invalid_program,
                                     .message = "shared array index is invalid",
                                     .location = stmt.location});
    }
    return {};
}

} // namespace runes::detail
