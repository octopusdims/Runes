#include <runes/ir.hpp>
#include "validation_detail.hpp"
#include "uniformity.hpp"

#include <bit>
#include <functional>
#include <limits>
#include <optional>
#include <span>

namespace runes::ir {
namespace {

[[nodiscard]] constexpr bool valid_value_type(Type type) noexcept {
    if (type.is_void() || type.lanes == 0u || type.lanes > 4u ||
        type.columns == 0u || type.columns > 4u) {
        return false;
    }
    if (type.columns == 1u) { return true; }
    return type.scalar == ScalarKind::f32 && type.lanes == type.columns &&
           type.lanes >= 2u;
}

[[nodiscard]] constexpr bool is_scalar(Type type, ScalarKind scalar) noexcept {
    return type.scalar == scalar && type.is_scalar();
}

[[nodiscard]] constexpr bool is_vector(Type type, ScalarKind scalar,
                                       std::uint8_t lanes) noexcept {
    return type.scalar == scalar && type.columns == 1u && type.lanes == lanes;
}

[[nodiscard]] std::expected<void, Error>
validate_resource_metadata(const Function &f) {
    for (std::size_t i = 0; i < f.parameters.size(); ++i) {
        const auto &parameter = f.parameters[i];
        const auto opaque = parameter.kind == ParameterKind::sampler ||
                            parameter.kind == ParameterKind::acceleration_structure;
        if ((opaque &&
             !parameter.element_type.is_void()) ||
            (!opaque &&
             !valid_value_type(parameter.element_type))) {
            return std::unexpected(Error{.code = ErrorCode::type_mismatch,
                                         .message = "resource parameter has an invalid element type"});
        }
        if (opaque &&
            parameter.access != Access::read) {
            return std::unexpected(Error{.code = ErrorCode::invalid_binding,
                .message = parameter.kind == ParameterKind::sampler ? "sampler parameters are read-only" :
                                                                    "acceleration structure parameters are read-only"});
        }
        if (parameter.kind == ParameterKind::uniform &&
            parameter.access != Access::read) {
            return std::unexpected(Error{.code = ErrorCode::invalid_binding,
                                         .message = "uniform parameters are read-only"});
        }
        if (parameter.kind == ParameterKind::acceleration_structure && f.entry != EntryKind::compute) {
            return std::unexpected(Error{.code = ErrorCode::unsupported,
                .message = "acceleration structures currently require a compute entry"});
        }
        if (parameter.kind == ParameterKind::buffer &&
            parameter.element_type.is_bool()) {
            return std::unexpected(Error{.code = ErrorCode::unsupported,
                                         .message = "bool buffers are deferred beyond v0.1"});
        }
        if (parameter.kind == ParameterKind::texture &&
            parameter.element_type != type_of<float4>()) {
            return std::unexpected(Error{.code = ErrorCode::unsupported,
                                         .message = "v0.1 textures require float4 elements"});
        }
    }
    for (const auto &allocation : f.private_allocations) {
        if (allocation.count == 0u || !valid_value_type(allocation.element_type)) {
            return std::unexpected(Error{.code = ErrorCode::invalid_program,
                                         .message = "private arrays require a type and positive size"});
        }
    }
    for (const auto &allocation : f.shared_allocations) {
        if (allocation.count == 0u || !valid_value_type(allocation.element_type)) {
            return std::unexpected(Error{.code = ErrorCode::invalid_program,
                                         .message = "shared arrays require a type and positive size"});
        }
    }
    return {};
}

[[nodiscard]] std::expected<void, Error>
validate_node_resources(const Function &f, const Node &node) {
    auto require_parameter = [&](ParameterKind kind, Access forbidden_access,
                                 std::string_view operation)
        -> std::expected<void, Error> {
        if (node.index >= f.parameters.size() ||
            f.parameters[node.index].kind != kind ||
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
                    .location = node.location, .node_id = node.id});
            }
            return require_parameter(ParameterKind::acceleration_structure, Access::write, "ray trace");
        case NodeKind::buffer_size:
            if (node.index >= f.parameters.size() ||
                f.parameters[node.index].kind != ParameterKind::buffer) {
                return std::unexpected(Error{.code = ErrorCode::invalid_binding,
                                             .message = "buffer size uses a non-buffer parameter",
                                             .location = node.location,
                                             .node_id = node.id});
            }
            break;
        case NodeKind::buffer_read:
            if (auto result = require_parameter(ParameterKind::buffer, Access::write,
                                                "buffer read"); !result) {
                return result;
            }
            break;
        case NodeKind::uniform_read:
            if (node.index >= f.parameters.size() ||
                f.parameters[node.index].kind != ParameterKind::uniform) {
                return std::unexpected(Error{.code = ErrorCode::invalid_binding,
                                             .message = "uniform read uses a non-uniform parameter",
                                             .location = node.location,
                                             .node_id = node.id});
            }
            break;
        case NodeKind::texture_size:
            if (node.index >= f.parameters.size() ||
                f.parameters[node.index].kind != ParameterKind::texture) {
                return std::unexpected(Error{.code = ErrorCode::invalid_binding,
                                             .message = "texture size uses a non-texture parameter",
                                             .location = node.location,
                                             .node_id = node.id});
            }
            break;
        case NodeKind::texture_read:
        case NodeKind::texture_sample_level:
            if (auto result = require_parameter(ParameterKind::texture, Access::write,
                                                "texture read"); !result) {
                return result;
            }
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
            if (node.index >= f.parameters.size() ||
                f.parameters[node.index].kind != ParameterKind::buffer ||
                f.parameters[node.index].access != Access::read_write ||
                !node.type.is_scalar() ||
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
        default: break;
    }
    return {};
}

[[nodiscard]] std::expected<void, Error>
validate_statement_resources(const Function &f, const Statement &stmt) {
    if (stmt.kind == StatementKind::buffer_write) {
        if (stmt.index >= f.parameters.size() ||
            f.parameters[stmt.index].kind != ParameterKind::buffer ||
            f.parameters[stmt.index].access == Access::read) {
            return std::unexpected(Error{.code = ErrorCode::invalid_binding,
                                         .message = "buffer write violates its resource contract",
                                         .location = stmt.location});
        }
    }
    if (stmt.kind == StatementKind::texture_write) {
        if (stmt.index >= f.parameters.size() ||
            f.parameters[stmt.index].kind != ParameterKind::texture ||
            f.parameters[stmt.index].access == Access::read) {
            return std::unexpected(Error{.code = ErrorCode::invalid_binding,
                                         .message = "texture write violates its resource contract",
                                         .location = stmt.location});
        }
    }
    if (stmt.kind == StatementKind::private_write &&
        stmt.index >= f.private_allocations.size()) {
        return std::unexpected(Error{.code = ErrorCode::invalid_program,
                                     .message = "private array index is invalid",
                                     .location = stmt.location});
    }
    if (stmt.kind == StatementKind::shared_write &&
        stmt.index >= f.shared_allocations.size()) {
        return std::unexpected(Error{.code = ErrorCode::invalid_program,
                                     .message = "shared array index is invalid",
                                     .location = stmt.location});
    }
    return {};
}

[[nodiscard]] std::expected<void, Error>
validate_node_types(const Function &f, const Node &node) {
    const auto fail = [&](std::string message) -> std::expected<void, Error> {
        return std::unexpected(Error{.code = ErrorCode::type_mismatch,
                                     .message = std::move(message),
                                     .location = node.location,
                                     .node_id = node.id});
    };
    if (!valid_value_type(node.type)) {
        return fail("IR node has an invalid value type");
    }

    std::uint32_t required_operands = 0u;
    switch (node.kind) {
        case NodeKind::trace_closest:
        case NodeKind::trace_occluded:
            required_operands = 3u;
            if (node.operands[3] != invalid_node) { return fail("ray trace has unexpected operands"); }
            break;
        case NodeKind::subgroup_sum:
        case NodeKind::trace_result:
            required_operands = 1u;
            for (std::size_t i = 1; i < node.operands.size(); ++i) {
                if (node.operands[i] != invalid_node) { return fail("trace projection has unexpected operands"); }
            }
            break;
        case NodeKind::intrinsic:
            required_operands = intrinsic_arity(node.intrinsic);
            if (!required_operands) { return fail("unknown math intrinsic"); }
            for (std::size_t i = required_operands; i < node.operands.size(); ++i) {
                if (node.operands[i] != invalid_node) {
                    return fail("math intrinsic has unexpected operands");
                }
            }
            break;
        case NodeKind::bitcast:
            required_operands = 1u;
            for (std::size_t i = 1; i < node.operands.size(); ++i) {
                if (node.operands[i] != invalid_node) { return fail("bitcast has unexpected operands"); }
            }
            break;
        case NodeKind::unary:
        case NodeKind::cast:
        case NodeKind::extract:
        case NodeKind::buffer_read:
        case NodeKind::texture_read:
        case NodeKind::private_read:
        case NodeKind::shared_read:
            required_operands = 1u;
            break;
        case NodeKind::binary:
        case NodeKind::texture_sample_level:
        case NodeKind::atomic_fetch_add:
            required_operands = 2u;
            break;
        case NodeKind::construct:
            required_operands = node.immediate[0];
            if (required_operands == 0u || required_operands > node.operands.size()) {
                return fail("IR construct has an invalid operand count");
            }
            break;
        default: break;
    }
    if (node.kind == NodeKind::subgroup_size || node.kind == NodeKind::subgroup_lane_id) {
        for (auto operand : node.operands)
            if (operand != invalid_node) return fail("subgroup query has unexpected operands");
    }
    for (std::uint32_t i = 0u; i < required_operands; ++i) {
        if (node.operands[i] == invalid_node || node.operands[i] >= f.nodes.size()) {
            return fail("IR node is missing a required operand");
        }
    }

    const auto type_of_operand = [&](std::size_t index) {
        return f.node(node.operands[index]).type;
    };
    const auto parameter = [&]() -> const Parameter * {
        return node.index < f.parameters.size() ? &f.parameters[node.index] : nullptr;
    };

    switch (node.kind) {
        case NodeKind::constant:
            if (node.type.storage_scalar_count() > node.immediate.size() ||
                node.type.is_matrix()) {
                return fail("constants must fit the scalar/vector immediate representation");
            }
            break;
        case NodeKind::local: break;
        case NodeKind::unary: {
            const auto operand = type_of_operand(0u);
            if (operand != node.type) {
                return fail("unary result type must match its operand");
            }
            if (node.unary == UnaryOp::logical_not &&
                !is_scalar(operand, ScalarKind::bool_)) {
                return fail("logical not requires a scalar bool");
            }
            if (node.unary == UnaryOp::negate && operand.is_bool()) {
                return fail("numeric negation does not accept bool values");
            }
            if (node.unary == UnaryOp::bit_not &&
                (!operand.is_integer() || operand.is_matrix())) {
                return fail("bitwise not requires an integer scalar or vector");
            }
            break;
        }
        case NodeKind::binary: {
            const auto lhs = type_of_operand(0u);
            const auto rhs = type_of_operand(1u);
            if (lhs != rhs) { return fail("binary operands must have identical types"); }
            if ((node.binary == BinaryOp::shift_left || node.binary == BinaryOp::shift_right) &&
                !is_scalar(lhs, ScalarKind::u32)) {
                return fail("masked shifts require u32 scalar operands");
            }
            const auto comparison = node.binary == BinaryOp::equal ||
                                    node.binary == BinaryOp::not_equal ||
                                    node.binary == BinaryOp::less ||
                                    node.binary == BinaryOp::less_equal ||
                                    node.binary == BinaryOp::greater ||
                                    node.binary == BinaryOp::greater_equal;
            const auto logical = node.binary == BinaryOp::logical_and ||
                                 node.binary == BinaryOp::logical_or;
            const auto bitwise = node.binary == BinaryOp::bit_and ||
                                 node.binary == BinaryOp::bit_or ||
                                 node.binary == BinaryOp::bit_xor;
            if (comparison) {
                if (!is_scalar(node.type, ScalarKind::bool_) || !lhs.is_scalar()) {
                    return fail("v0.1 comparisons require scalar operands and return bool");
                }
                if (lhs.is_bool() && node.binary != BinaryOp::equal &&
                    node.binary != BinaryOp::not_equal) {
                    return fail("ordered comparisons do not accept bool operands");
                }
            } else if (logical) {
                if (!is_scalar(lhs, ScalarKind::bool_) || node.type != lhs) {
                    return fail("logical operators require scalar bool operands");
                }
            } else {
                if (node.type != lhs || lhs.is_bool()) {
                    return fail("arithmetic result type must match non-bool operands");
                }
                if ((node.binary == BinaryOp::modulo || bitwise) &&
                    (!lhs.is_integer() || lhs.is_matrix())) {
                    return fail("integer operators require integer operands");
                }
                if (node.binary == BinaryOp::divide && lhs.is_matrix()) {
                    return fail("v0.1 does not define matrix division");
                }
            }
            break;
        }
        case NodeKind::trace_closest:
        case NodeKind::trace_occluded:
            if (node.type != type_of<bool>() || type_of_operand(0u) != type_of<float4>() ||
                type_of_operand(1u) != type_of<float4>() || type_of_operand(2u) != type_of<std::uint32_t>()) {
                return fail("ray trace requires packed float4 origin/direction, u32 mask and bool result");
            }
            break;
        case NodeKind::trace_result: {
            if (f.node(node.operands[0]).kind != NodeKind::trace_closest ||
                node.index > static_cast<std::uint32_t>(TraceResultKind::barycentric)) {
                return fail("trace projection requires a closest trace and a valid field");
            }
            const auto field = static_cast<TraceResultKind>(node.index);
            const auto expected = field == TraceResultKind::distance ? type_of<float>() :
                field == TraceResultKind::barycentric ? type_of<float2>() : type_of<std::uint32_t>();
            if (node.type != expected) { return fail("trace projection result type does not match its field"); }
            break;
        }
        case NodeKind::intrinsic: {
            const auto input = type_of_operand(0u);
            if (input.scalar != ScalarKind::f32 || input.is_matrix()) {
                return fail("math intrinsics require f32 scalar or vector operands");
            }
            for (unsigned i = 1; i < intrinsic_arity(node.intrinsic); ++i) {
                if (input != type_of_operand(i)) {
                    return fail("math operands must have identical types");
                }
            }
            auto result = input;
            if (node.intrinsic == IntrinsicOp::isfinite) { result.scalar = ScalarKind::bool_; }
            if (node.type != result) {
                return fail("math intrinsic result type does not match its operation and operand shape");
            }
            break;
        }
        case NodeKind::bitcast: {
            const auto source = type_of_operand(0u);
            if (source.is_bool() || node.type.is_bool() || source.is_matrix() ||
                node.type.is_matrix() || source.lanes != node.type.lanes) {
                return fail("bitcasts preserve shape and require f32/i32/u32 scalar or vector types");
            }
            break;
        }
        case NodeKind::cast: {
            const auto source = type_of_operand(0u);
            if (source.lanes != node.type.lanes ||
                source.columns != node.type.columns || source.is_matrix()) {
                return fail("casts preserve shape and do not accept matrices in v0.1");
            }
            break;
        }
        case NodeKind::construct:
            if (node.type.is_vector()) {
                if (node.immediate[0] != node.type.lanes) {
                    return fail("vector construct operand count does not match its width");
                }
                for (std::uint32_t i = 0u; i < node.immediate[0]; ++i) {
                    if (!is_scalar(type_of_operand(i), node.type.scalar)) {
                        return fail("vector components must match the vector scalar type");
                    }
                }
            } else if (node.type.is_matrix()) {
                if (node.immediate[0] != node.type.columns) {
                    return fail("matrix construct operand count does not match its width");
                }
                for (std::uint32_t i = 0u; i < node.immediate[0]; ++i) {
                    if (!is_vector(type_of_operand(i), node.type.scalar,
                                   node.type.lanes)) {
                        return fail("matrix columns must match its column vector type");
                    }
                }
            } else {
                return fail("construct nodes must produce a vector or matrix");
            }
            break;
        case NodeKind::extract: {
            const auto aggregate = type_of_operand(0u);
            if (aggregate.is_vector()) {
                if (node.index >= aggregate.lanes ||
                    !is_scalar(node.type, aggregate.scalar)) {
                    return fail("vector extract index or result type is invalid");
                }
            } else if (aggregate.is_matrix()) {
                if (node.index >= aggregate.columns ||
                    !is_vector(node.type, aggregate.scalar, aggregate.lanes)) {
                    return fail("matrix extract index or result type is invalid");
                }
            } else {
                return fail("extract requires a vector or matrix operand");
            }
            break;
        }
        case NodeKind::subgroup_sum:
            if (!is_scalar(node.type, ScalarKind::f32) || type_of_operand(0u) != node.type)
                return fail("subgroup sum requires one scalar f32 operand and result");
            break;
        case NodeKind::subgroup_size:
        case NodeKind::subgroup_lane_id:
            if (!is_scalar(node.type, ScalarKind::u32) || node.index != 0u)
                return fail("subgroup query must return scalar u32 with index zero");
            break;
        case NodeKind::dispatch_id:
        case NodeKind::dispatch_size:
        case NodeKind::thread_id:
        case NodeKind::threadgroup_id:
        case NodeKind::threadgroup_size:
            if (!is_scalar(node.type, ScalarKind::u32) || node.index >= 3u) {
                return fail("compute builtin must be a valid u32 component");
            }
            break;
        case NodeKind::vertex_id:
        case NodeKind::instance_id:
            if (!is_scalar(node.type, ScalarKind::u32)) {
                return fail("vertex/instance ID must have type u32");
            }
            break;
        case NodeKind::stage_input: break;
        case NodeKind::buffer_size:
            if (!is_scalar(node.type, ScalarKind::u32)) {
                return fail("buffer size must have type u32");
            }
            break;
        case NodeKind::buffer_read:
            if (parameter() != nullptr &&
                (node.type != parameter()->element_type ||
                 !is_scalar(type_of_operand(0u), ScalarKind::u32))) {
                return fail("buffer read index or result type does not match its parameter");
            }
            break;
        case NodeKind::uniform_read:
            if (parameter() != nullptr && node.type != parameter()->element_type) {
                return fail("uniform read type does not match its parameter");
            }
            break;
        case NodeKind::texture_size:
            if (!is_scalar(node.type, ScalarKind::u32) || node.immediate[0] >= 2u) {
                return fail("texture extent query must select x or y and return u32");
            }
            break;
        case NodeKind::texture_read:
            if (parameter() != nullptr &&
                (node.type != parameter()->element_type ||
                 !is_vector(type_of_operand(0u), ScalarKind::u32, 2u))) {
                return fail("texture read requires uint2 coordinates and a matching result type");
            }
            break;
        case NodeKind::texture_sample_level:
            if (parameter() != nullptr &&
                (node.type != parameter()->element_type ||
                 !is_vector(type_of_operand(0u), ScalarKind::f32, 2u) ||
                 !is_scalar(type_of_operand(1u), ScalarKind::f32))) {
                return fail("texture sampling requires float2 UV, float LOD, and a matching result");
            }
            if (f.node(node.operands[1]).kind != NodeKind::constant ||
                std::bit_cast<float>(f.node(node.operands[1]).immediate[0]) != 0.0f) {
                return std::unexpected(Error{
                    .code = ErrorCode::unsupported,
                    .message = "v0.1 textures only expose explicit constant LOD 0",
                    .location = node.location,
                    .node_id = node.id,
                });
            }
            break;
        case NodeKind::private_read:
            if (node.index < f.private_allocations.size() &&
                (node.type != f.private_allocations[node.index].element_type ||
                 !is_scalar(type_of_operand(0u), ScalarKind::u32))) {
                return fail("private array read has an invalid index or result type");
            }
            break;
        case NodeKind::shared_read:
            if (node.index < f.shared_allocations.size() &&
                (node.type != f.shared_allocations[node.index].element_type ||
                 !is_scalar(type_of_operand(0u), ScalarKind::u32))) {
                return fail("shared array read has an invalid index or result type");
            }
            break;
        case NodeKind::atomic_fetch_add:
            if (parameter() != nullptr &&
                (node.type != parameter()->element_type ||
                 !is_scalar(type_of_operand(0u), ScalarKind::u32) ||
                 type_of_operand(1u) != node.type)) {
                return fail("atomic add index or value type does not match its parameter");
            }
            break;
    }
    return {};
}

[[nodiscard]] std::expected<void, Error>
validate_statement_types(const Function &f, const Statement &statement) {
    const auto fail = [&](ErrorCode code, std::string message,
                          NodeId node = invalid_node) -> std::expected<void, Error> {
        return std::unexpected(Error{
            .code = code,
            .message = std::move(message),
            .location = statement.location,
            .node_id = node == invalid_node
                           ? std::numeric_limits<std::uint32_t>::max() : node,
        });
    };

    std::uint32_t required_operands = 0u;
    switch (statement.kind) {
        case StatementKind::declare_local:
        case StatementKind::set_position:
        case StatementKind::set_varying:
        case StatementKind::set_color:
        case StatementKind::if_:
        case StatementKind::while_:
        case StatementKind::expression:
            required_operands = 1u;
            break;
        case StatementKind::assign_local:
        case StatementKind::buffer_write:
        case StatementKind::texture_write:
        case StatementKind::private_write:
        case StatementKind::shared_write:
            required_operands = 2u;
            break;
        case StatementKind::for_: required_operands = 4u; break;
        default: break;
    }
    for (std::uint32_t i = 0u; i < required_operands; ++i) {
        if (statement.operands[i] == invalid_node ||
            statement.operands[i] >= f.nodes.size()) {
            return fail(ErrorCode::invalid_program,
                        "IR statement is missing a required operand");
        }
    }
    const auto structured = statement.kind == StatementKind::if_ ||
                            statement.kind == StatementKind::for_ ||
                            statement.kind == StatementKind::while_ ||
                            statement.kind == StatementKind::loop ||
                            statement.kind == StatementKind::tile_dot;
    if (structured && statement.body == invalid_block) {
        return fail(ErrorCode::invalid_control_flow,
                    "structured control flow is missing its body block");
    }

    const auto operand_type = [&](std::size_t index) {
        return f.node(statement.operands[index]).type;
    };
    switch (statement.kind) {
        case StatementKind::tile_dot: {
            if (f.entry != EntryKind::compute || statement.index >= f.tile_dots.size())
                return fail(ErrorCode::invalid_program, "tile dot has no valid compute descriptor");
            const auto &dot = f.tile_dots[statement.index];
            const auto valid_shared = [&](std::uint32_t id, std::uint64_t count) {
                return id < f.shared_allocations.size() &&
                    f.shared_allocations[id].element_type == type_of<float>() &&
                    f.shared_allocations[id].count >= count;
            };
            if (!dot.m || !dot.n || !dot.k || !dot.group_size ||
                !valid_shared(dot.shared_a, std::uint64_t(dot.m)*dot.k) ||
                !valid_shared(dot.shared_b, std::uint64_t(dot.k)*dot.n) ||
                dot.private_output >= f.private_allocations.size() ||
                f.private_allocations[dot.private_output].element_type != type_of<float>() ||
                f.private_allocations[dot.private_output].count <
                    (std::uint64_t(dot.m)*dot.n + dot.group_size-1)/dot.group_size)
                return fail(ErrorCode::invalid_program, "tile dot descriptor exceeds its storage");
            if (statement.else_body != invalid_block)
                return fail(ErrorCode::invalid_control_flow, "tile dot cannot have an alternate body");
            break;
        }
        case StatementKind::declare_local:
            if (f.node(statement.operands[0]).kind != NodeKind::local) {
                return fail(ErrorCode::type_mismatch,
                            "local declaration must reference a local node",
                            statement.operands[0]);
            }
            if (statement.operands[1] != invalid_node &&
                operand_type(0u) != operand_type(1u)) {
                return fail(ErrorCode::type_mismatch,
                            "local initializer type does not match its declaration",
                            statement.operands[1]);
            }
            break;
        case StatementKind::assign_local:
            if (f.node(statement.operands[0]).kind != NodeKind::local ||
                operand_type(0u) != operand_type(1u)) {
                return fail(ErrorCode::type_mismatch,
                            "local assignment types do not match",
                            statement.operands[1]);
            }
            break;
        case StatementKind::buffer_write:
            if (statement.index < f.parameters.size() &&
                f.parameters[statement.index].kind == ParameterKind::buffer &&
                (!is_scalar(operand_type(0u), ScalarKind::u32) ||
                 operand_type(1u) != f.parameters[statement.index].element_type)) {
                return fail(ErrorCode::type_mismatch,
                            "buffer write index or value type is invalid",
                            statement.operands[1]);
            }
            break;
        case StatementKind::texture_write:
            if (statement.index < f.parameters.size() &&
                f.parameters[statement.index].kind == ParameterKind::texture &&
                (!is_vector(operand_type(0u), ScalarKind::u32, 2u) ||
                 operand_type(1u) != f.parameters[statement.index].element_type)) {
                return fail(ErrorCode::type_mismatch,
                            "texture write requires uint2 coordinates and a matching value",
                            statement.operands[1]);
            }
            break;
        case StatementKind::private_write:
            if (statement.index < f.private_allocations.size() &&
                (!is_scalar(operand_type(0u), ScalarKind::u32) ||
                 operand_type(1u) !=
                     f.private_allocations[statement.index].element_type)) {
                return fail(ErrorCode::type_mismatch,
                            "private array write index or value type is invalid",
                            statement.operands[1]);
            }
            break;
        case StatementKind::shared_write:
            if (statement.index < f.shared_allocations.size() &&
                (!is_scalar(operand_type(0u), ScalarKind::u32) ||
                 operand_type(1u) !=
                     f.shared_allocations[statement.index].element_type)) {
                return fail(ErrorCode::type_mismatch,
                            "shared array write index or value type is invalid",
                            statement.operands[1]);
            }
            break;
        case StatementKind::set_position:
            if (operand_type(0u) != type_of<float4>()) {
                return fail(ErrorCode::type_mismatch,
                            "vertex position must have type float4",
                            statement.operands[0]);
            }
            break;
        case StatementKind::set_color:
            if (statement.index != 0u || operand_type(0u) != type_of<float4>()) {
                return fail(ErrorCode::type_mismatch,
                            "v0.1 color output must be float4 attachment zero",
                            statement.operands[0]);
            }
            break;
        case StatementKind::return_:
            if (statement.operands[0] != invalid_node) {
                return fail(ErrorCode::type_mismatch,
                            "entry points cannot return a value",
                            statement.operands[0]);
            }
            break;
        case StatementKind::if_:
        case StatementKind::while_:
            if (!is_scalar(operand_type(0u), ScalarKind::bool_)) {
                return fail(ErrorCode::type_mismatch,
                            "control-flow condition must be a scalar bool",
                            statement.operands[0]);
            }
            break;
        case StatementKind::for_:
            if (f.node(statement.operands[0]).kind != NodeKind::local ||
                !is_scalar(operand_type(0u), ScalarKind::u32) ||
                !is_scalar(operand_type(1u), ScalarKind::u32) ||
                !is_scalar(operand_type(2u), ScalarKind::u32) ||
                !is_scalar(operand_type(3u), ScalarKind::u32)) {
                return fail(ErrorCode::type_mismatch,
                            "for loop induction and bounds must have type u32");
            }
            if (f.node(statement.operands[3]).kind != NodeKind::constant ||
                f.node(statement.operands[3]).immediate[0] == 0u) {
                return fail(ErrorCode::invalid_control_flow,
                            "v0.1 requires a positive compile-time for-loop step",
                            statement.operands[3]);
            }
            break;
        default: break;
    }
    return {};
}

[[nodiscard]] std::expected<void, Error>
validate_block(const Function &f, BlockId id, std::uint32_t loop_depth,
               std::vector<bool> &active) {
    if (id >= f.blocks.size()) {
        return std::unexpected(Error{.code = ErrorCode::invalid_control_flow,
                                     .message = "statement references an invalid block"});
    }
    if (active[id]) {
        return std::unexpected(Error{.code = ErrorCode::invalid_control_flow,
                                     .message = "structured IR block graph contains a cycle"});
    }
    active[id] = true;
    for (const auto &stmt : f.block(id).statements) {
        for (auto operand : stmt.operands) {
            if (operand != invalid_node && operand >= f.nodes.size()) {
                active[id] = false;
                return std::unexpected(Error{.code = ErrorCode::invalid_program,
                                             .message = "statement references an invalid node",
                                             .location = stmt.location});
            }
        }
        if (stmt.body != invalid_block && stmt.body >= f.blocks.size()) {
            active[id] = false;
            return std::unexpected(Error{.code = ErrorCode::invalid_control_flow,
                                         .message = "statement references an invalid body block",
                                         .location = stmt.location});
        }
        if (stmt.else_body != invalid_block && stmt.else_body >= f.blocks.size()) {
            active[id] = false;
            return std::unexpected(Error{.code = ErrorCode::invalid_control_flow,
                                         .message = "statement references an invalid else block",
                                         .location = stmt.location});
        }
        if (auto result = validate_statement_types(f, stmt); !result) {
            active[id] = false;
            return result;
        }
        if ((stmt.kind == StatementKind::if_ || stmt.kind == StatementKind::while_) &&
            (stmt.operands[0] == invalid_node ||
             !f.node(stmt.operands[0]).type.is_bool() ||
             !f.node(stmt.operands[0]).type.is_scalar())) {
            active[id] = false;
            return std::unexpected(Error{.code = ErrorCode::type_mismatch,
                                         .message = "control-flow condition must be bool",
                                         .location = stmt.location,
                                         .node_id = stmt.operands[0]});
        }
        if ((stmt.kind == StatementKind::break_ ||
             stmt.kind == StatementKind::continue_) && loop_depth == 0u) {
            active[id] = false;
            return std::unexpected(Error{.code = ErrorCode::invalid_control_flow,
                                         .message = "break/continue must be inside a device loop",
                                         .location = stmt.location});
        }
        if (stmt.kind == StatementKind::barrier && f.entry != EntryKind::compute) {
            active[id] = false;
            return std::unexpected(Error{
                .code = ErrorCode::invalid_program,
                .message = "barriers are only valid in compute kernels",
                .location = stmt.location});
        }
        if ((stmt.kind == StatementKind::set_position ||
             stmt.kind == StatementKind::set_varying) &&
            f.entry != EntryKind::vertex) {
            active[id] = false;
            return std::unexpected(Error{.code = ErrorCode::invalid_program,
                                         .message = "vertex output used outside a vertex entry",
                                         .location = stmt.location});
        }
        if (stmt.kind == StatementKind::set_color && f.entry != EntryKind::fragment) {
            active[id] = false;
            return std::unexpected(Error{.code = ErrorCode::invalid_program,
                                         .message = "fragment output used outside a fragment entry",
                                         .location = stmt.location});
        }
        if (stmt.kind == StatementKind::set_position &&
            f.node(stmt.operands[0]).type != type_of<float4>()) {
            active[id] = false;
            return std::unexpected(Error{.code = ErrorCode::type_mismatch,
                                         .message = "vertex position must be float4",
                                         .location = stmt.location,
                                         .node_id = stmt.operands[0]});
        }
        if (stmt.kind == StatementKind::set_color &&
            (stmt.index != 0u || f.node(stmt.operands[0]).type != type_of<float4>())) {
            active[id] = false;
            return std::unexpected(Error{.code = ErrorCode::type_mismatch,
                                         .message = "v0.1 supports one float4 color attachment",
                                         .location = stmt.location,
                                         .node_id = stmt.operands[0]});
        }
        if (auto result = validate_statement_resources(f, stmt); !result) {
            active[id] = false;
            return result;
        }
        const auto nested_loop_depth = loop_depth +
            (stmt.kind == StatementKind::for_ || stmt.kind == StatementKind::while_ ||
             stmt.kind == StatementKind::loop ? 1u : 0u);
        if (stmt.body != invalid_block) {
            if (auto result = validate_block(f, stmt.body, nested_loop_depth,
                                             active); !result) {
                active[id] = false;
                return result;
            }
        }
        if (stmt.else_body != invalid_block) {
            if (auto result = validate_block(f, stmt.else_body, loop_depth,
                                             active); !result) {
                active[id] = false;
                return result;
            }
        }
    }
    active[id] = false;
    return {};
}

// Type checking is not enough: a well-typed node may still refer to a value
// whose declaration is in another branch or has not executed yet.
class ScopeValidator {
    const Function &_function;
    std::vector<bool> _available, _declared;
    std::vector<std::uint64_t> _visited;
    std::uint64_t _epoch{0};

    std::expected<void, Error> fail(NodeId id, std::string message) const {
        return std::unexpected(Error{.code = ErrorCode::invalid_program,
                                     .message = std::move(message),
                                     .location = _function.node(id).location,
                                     .node_id = id});
    }
    std::expected<void, Error> visit(NodeId id) {
        if (id == invalid_node || _visited[id] == _epoch) { return {}; }
        _visited[id] = _epoch;
        const auto &node = _function.node(id);
        if (node.kind == NodeKind::local || is_collective(node.kind) || node.kind == NodeKind::atomic_fetch_add ||
            node.kind == NodeKind::trace_closest || node.kind == NodeKind::trace_occluded) {
            if (!_available[id]) {
                return fail(id, "value is used before its declaration or outside its scope");
            }
            return {};
        }
        for (auto operand : node.operands) {
            if (auto result = visit(operand); !result) { return result; }
        }
        return {};
    }
    std::expected<void, Error> use(NodeId id) {
        ++_epoch;
        return visit(id);
    }
    std::expected<void, Error> declare(NodeId id) {
        if (_declared[id]) { return fail(id, "value has multiple declarations"); }
        _declared[id] = _available[id] = true;
        return {};
    }
    std::expected<void, Error> block(BlockId id) {
        std::vector<NodeId> declarations;
        for (const auto &statement : _function.block(id).statements) {
            const auto &operands = statement.operands;
            if (statement.kind == StatementKind::declare_local) {
                if (auto result = use(operands[1]); !result) { return result; }
                if (auto result = declare(operands[0]); !result) { return result; }
                declarations.push_back(operands[0]);
                continue;
            }
            if (statement.kind == StatementKind::expression &&
                (is_collective(_function.node(operands[0]).kind) ||
                 _function.node(operands[0]).kind == NodeKind::atomic_fetch_add ||
                 _function.node(operands[0]).kind == NodeKind::trace_closest ||
                 _function.node(operands[0]).kind == NodeKind::trace_occluded)) {
                for (auto operand : _function.node(operands[0]).operands) {
                    if (auto result = use(operand); !result) { return result; }
                }
                if (auto result = declare(operands[0]); !result) { return result; }
                declarations.push_back(operands[0]);
                continue;
            }
            if (statement.kind == StatementKind::for_) {
                if (auto result = use(operands[1]); !result) { return result; }
                if (auto result = declare(operands[0]); !result) { return result; }
                if (auto result = use(operands[2]); !result) { return result; }
                if (auto result = use(operands[3]); !result) { return result; }
                if (auto result = block(statement.body); !result) { return result; }
                _available[operands[0]] = false;
                continue;
            }
            for (auto operand : operands) {
                if (auto result = use(operand); !result) { return result; }
            }
            if (statement.body != invalid_block) {
                if (auto result = block(statement.body); !result) { return result; }
            }
            if (statement.else_body != invalid_block) {
                if (auto result = block(statement.else_body); !result) { return result; }
            }
        }
        for (auto local : declarations) { _available[local] = false; }
        return {};
    }
public:
    explicit ScopeValidator(const Function &function)
        : _function{function}, _available(function.nodes.size()),
          _declared(function.nodes.size()), _visited(function.nodes.size()) {}
    std::expected<void, Error> run(std::span<const NodeId> collective_nodes) {
        if (auto result = block(_function.entry_block); !result) return result;
        for (const auto id : collective_nodes)
            if (!_declared[id])
                return fail(id, "collective result requires one anchored expression statement");
        return {};
    }
};

std::expected<void, Error> validate_node_graph(const Function &function) {
    std::vector<std::uint8_t> marks(function.nodes.size());
    std::function<std::expected<void, Error>(NodeId)> visit = [&](NodeId id) -> std::expected<void, Error> {
        if (id == invalid_node || marks[id] == 2) { return {}; }
        if (marks[id] == 1) {
            return std::unexpected(Error{.code = ErrorCode::invalid_program,
                                         .message = "IR expression graph contains a cycle",
                                         .location = function.node(id).location,
                                         .node_id = id});
        }
        marks[id] = 1;
        for (auto operand : function.node(id).operands) {
            if (auto result = visit(operand); !result) { return result; }
        }
        marks[id] = 2;
        return {};
    };
    for (const auto &node : function.nodes) {
        if (auto result = visit(node.id); !result) { return result; }
    }
    return {};
}

// This runs on expanded, structurally validated entry IR. A value is uniform
// only when all active invocations in a threadgroup are proven to agree. Memory
// loads remain divergent even with a uniform address: aliasing and intervening
// writes are deliberately outside this analysis.
class UniformityValidator {
    using State = std::vector<std::uint8_t>;
    struct Flow {
        State values;
        bool falls_through{true};
        bool converged{true};
        std::optional<State> breaks;
        std::optional<State> continues;
        bool divergent_break{false};
        bool divergent_continue{false};
    };

    const Function &_function;
    State _memo;
    std::vector<std::uint64_t> _visited;
    std::uint64_t _epoch{0};
    std::vector<std::int8_t> _barriers;

    static void join(State &left, const State &right) {
        for (std::size_t i = 0; i < left.size(); ++i) left[i] &= right[i];
    }
    static void join(std::optional<State> &left, const State &right) {
        if (left) join(*left, right);
        else left = right;
    }
    static void merge_exits(Flow &into, const Flow &from) {
        if (from.breaks) join(into.breaks, *from.breaks);
        if (from.continues) join(into.continues, *from.continues);
        into.divergent_break |= from.divergent_break;
        into.divergent_continue |= from.divergent_continue;
    }
    static std::unexpected<Error> fail(const Statement &statement,
                                       std::string message) {
        return std::unexpected(Error{.code = ErrorCode::divergent_barrier,
                                      .message = std::move(message),
                                      .location = statement.location});
    }
    bool visit(NodeId id, const State &values) {
        if (id == invalid_node) return true;
        if (_visited[id] == _epoch) return _memo[id] != 0;
        _visited[id] = _epoch;
        const auto &node = _function.node(id);
        bool uniform = false;
        switch (node.kind) {
            case NodeKind::constant:
            case NodeKind::uniform_read:
            case NodeKind::dispatch_size:
            case NodeKind::threadgroup_id:
            case NodeKind::threadgroup_size:
            case NodeKind::buffer_size:
            case NodeKind::texture_size:
                uniform = true;
                break;
            case NodeKind::local:
                uniform = values[id] != 0;
                break;
            case NodeKind::unary:
            case NodeKind::binary:
            case NodeKind::cast:
            case NodeKind::construct:
            case NodeKind::extract:
            case NodeKind::intrinsic:
            case NodeKind::bitcast:
                uniform = true;
                for (auto operand : node.operands) uniform &= visit(operand, values);
                break;
            default: break;
        }
        _memo[id] = static_cast<std::uint8_t>(uniform);
        return uniform;
    }
    bool uniform(NodeId id, const State &values) {
        // Nodes may depend on mutable locals, so expression memoization is valid
        // for one evaluation only, never across assignments or loop iterations.
        ++_epoch;
        return visit(id, values);
    }
    bool contains_barrier(BlockId id) {
        if (id == invalid_block) return false;
        if (_barriers[id] >= 0) return _barriers[id] != 0;
        bool found = false;
        for (const auto &statement : _function.block(id).statements) {
            found |= statement.kind == StatementKind::barrier ||
                     statement.kind == StatementKind::tile_dot ||
                     (statement.kind == StatementKind::expression &&
                      is_collective(_function.node(statement.operands[0]).kind)) ||
                     contains_barrier(statement.body) ||
                     contains_barrier(statement.else_body);
        }
        _barriers[id] = static_cast<std::int8_t>(found);
        return found;
    }
    std::expected<Flow, Error> loop(const Statement &statement,
                                     const State &input, bool converged) {
        const bool has_barrier = contains_barrier(statement.body);
        bool uniform_bounds = true;
        if (statement.kind == StatementKind::for_) {
            uniform_bounds = uniform(statement.operands[1], input) &&
                             uniform(statement.operands[3], input);
        }
        State header = input;
        bool divergent_iteration = false;
        for (;;) {
            auto body_input = header;
            bool body_converged = converged && !divergent_iteration;
            if (statement.kind == StatementKind::for_) {
                // DSL bounds are immutable snapshots. Raw IR may reference
                // a mutable local that native generators reload each iteration.
                body_converged &= uniform_bounds &&
                                  uniform(statement.operands[2], header);
                body_input[statement.operands[0]] =
                    static_cast<std::uint8_t>(body_converged);
            } else if (statement.kind == StatementKind::while_) {
                body_converged &= uniform(statement.operands[0], header);
            }
            auto body = block(statement.body, std::move(body_input),
                              body_converged, has_barrier);
            if (!body) return std::unexpected(body.error());
            auto next_header = input;
            if (body->falls_through) join(next_header, body->values);
            if (body->continues) join(next_header, *body->continues);
            const bool next_divergent_iteration = divergent_iteration ||
                body->divergent_break || body->divergent_continue;
            if (header == next_header &&
                divergent_iteration == next_divergent_iteration) {
                Flow result{.values = std::move(next_header),
                            .converged = converged};
                if (statement.kind == StatementKind::loop) {
                    // An unconditional loop has no zero-trip/condition exit.
                    result.falls_through = body->breaks.has_value();
                    if (body->breaks) result.values = std::move(*body->breaks);
                } else if (body->breaks) {
                    join(result.values, *body->breaks);
                }
                return result;
            }
            // The two-point lattice only loses uniformity at loop headers.
            // Include continue edges, but keep break environments separate so
            // a later assignment cannot hide a divergent value on an exit.
            header = std::move(next_header);
            divergent_iteration = next_divergent_iteration;
        }
    }
    std::expected<Flow, Error> block(BlockId id, State input, bool converged,
                                      bool loop_has_barrier) {
        Flow result{.values = std::move(input), .converged = converged};
        if (id == invalid_block) return result;
        for (const auto &statement : _function.block(id).statements) {
            if (!result.falls_through) break;
            switch (statement.kind) {
                case StatementKind::declare_local:
                case StatementKind::assign_local:
                    result.values[statement.operands[0]] =
                        static_cast<std::uint8_t>(result.converged &&
                            uniform(statement.operands[1], result.values));
                    break;
                case StatementKind::expression:
                    if (is_collective(_function.node(statement.operands[0]).kind) && !result.converged)
                        return fail(statement, "subgroup collective requires provably workgroup-uniform control flow");
                    break;
                case StatementKind::barrier:
                    if (!result.converged) {
                        return fail(statement,
                            "threadgroup barrier requires provably uniform control flow");
                    }
                    break;
                case StatementKind::tile_dot: {
                    if (!result.converged) return fail(statement, "tile dot requires provably uniform control flow");
                    auto fallback = block(statement.body, result.values, result.converged, loop_has_barrier);
                    if (!fallback) return std::unexpected(fallback.error());
                    result.values = std::move(fallback->values);
                    break;
                }
                case StatementKind::break_:
                case StatementKind::continue_: {
                    const bool is_break = statement.kind == StatementKind::break_;
                    if (loop_has_barrier && !result.converged) {
                        return fail(statement, is_break
                            ? "divergent break may skip a synchronization or collective iteration"
                            : "divergent continue may skip a synchronization or collective");
                    }
                    if (is_break) {
                        join(result.breaks, result.values);
                        result.divergent_break |= !result.converged;
                    } else {
                        join(result.continues, result.values);
                        result.divergent_continue |= !result.converged;
                    }
                    result.falls_through = false;
                    break;
                }
                case StatementKind::if_: {
                    const bool arm_converged = result.converged &&
                        uniform(statement.operands[0], result.values);
                    auto yes = block(statement.body, result.values,
                                     arm_converged, loop_has_barrier);
                    if (!yes) return std::unexpected(yes.error());
                    auto no = block(statement.else_body, result.values,
                                    arm_converged, loop_has_barrier);
                    if (!no) return std::unexpected(no.error());
                    if (yes->falls_through && no->falls_through) {
                        result.values = std::move(yes->values);
                        join(result.values, no->values);
                    } else if (yes->falls_through) {
                        result.values = std::move(yes->values);
                    } else if (no->falls_through) {
                        result.values = std::move(no->values);
                    }
                    result.falls_through = yes->falls_through || no->falls_through;
                    // Structured branches reconverge at their merge only if
                    // no subset of the group escaped through break/continue.
                    result.converged &= !yes->divergent_break &&
                        !yes->divergent_continue && !no->divergent_break &&
                        !no->divergent_continue;
                    merge_exits(result, *yes);
                    merge_exits(result, *no);
                    break;
                }
                case StatementKind::for_:
                case StatementKind::while_:
                case StatementKind::loop: {
                    auto nested = loop(statement, result.values, result.converged);
                    if (!nested) return std::unexpected(nested.error());
                    result.values = std::move(nested->values);
                    result.falls_through = nested->falls_through;
                    // A loop consumes its own exits. Its merge restores the
                    // surrounding control; lane-dependent values stay tainted.
                    break;
                }
                default: break;
            }
        }
        return result;
    }
public:
    explicit UniformityValidator(const Function &function)
        : _function{function}, _memo(function.nodes.size()),
          _visited(function.nodes.size()), _barriers(function.blocks.size(), -1) {}
    std::expected<void, Error> run() {
        auto result = block(_function.entry_block,
                            State(_function.nodes.size()), true, false);
        if (!result) return std::unexpected(result.error());
        return {};
    }
};

} // namespace

std::expected<void, Error> detail::validate_recorded_resources(const Function &f) {
    return validate_resource_metadata(f);
}

std::expected<void, Error> detail::validate_recorded_node_types(const Function &f, const Node &node) {
    if (auto result = validate_node_types(f, node); !result) { return result; }
    return validate_node_resources(f, node);
}

std::expected<void, Error> detail::validate_recorded_statement_types(const Function &f, const Statement &statement) {
    if (auto result = validate_statement_types(f, statement); !result) { return result; }
    return validate_statement_resources(f, statement);
}

std::expected<void, Error> validate(const Function &f) {
    if (f.blocks.empty() || f.entry_block >= f.blocks.size()) {
        return std::unexpected(Error{.code = ErrorCode::invalid_program,
                                     .message = "function has no valid entry block"});
    }
    if ((f.entry == EntryKind::compute && (f.dimensions < 1u || f.dimensions > 3u)) ||
        (f.entry != EntryKind::compute && f.dimensions != 0u)) {
        return std::unexpected(Error{.code = ErrorCode::invalid_program,
                                     .message = "entry point has invalid dimensionality"});
    }
    for (std::size_t i = 0; i < f.blocks.size(); ++i) {
        if (f.blocks[i].id != i) {
            return std::unexpected(Error{.code = ErrorCode::invalid_program,
                                         .message = "block ids are not stable and contiguous"});
        }
    }
    if (auto result = validate_resource_metadata(f); !result) { return result; }
    if (!f.shared_allocations.empty() && f.entry != EntryKind::compute) {
        return std::unexpected(Error{.code = ErrorCode::invalid_program,
                                     .message = "shared memory is only valid in compute kernels"});
    }
    std::vector<NodeId> collective_nodes;
    for (std::size_t i = 0; i < f.nodes.size(); ++i) {
        if (f.nodes[i].id != i) {
            return std::unexpected(Error{.code = ErrorCode::invalid_program,
                                         .message = "node ids are not stable and contiguous",
                                         .node_id = static_cast<std::uint32_t>(i)});
        }
        for (auto operand : f.nodes[i].operands) {
            if (operand != invalid_node && operand >= f.nodes.size()) {
                return std::unexpected(Error{.code = ErrorCode::invalid_program,
                                             .message = "node references an invalid operand",
                                             .location = f.nodes[i].location,
                                             .node_id = static_cast<std::uint32_t>(i)});
            }
        }
        const auto &node = f.nodes[i];
        if (auto result = validate_node_types(f, node); !result) {
            return result;
        }
        if (auto result = validate_node_resources(f, node); !result) { return result; }
        switch (node.kind) {
            case NodeKind::stage_input:
            case NodeKind::vertex_id:
            case NodeKind::instance_id:
                if (f.entry == EntryKind::compute) {
                    return std::unexpected(Error{.code = ErrorCode::invalid_program,
                                                 .message = "raster input used in a compute kernel",
                                                 .location = node.location,
                                                 .node_id = node.id});
                }
                break;
            case NodeKind::subgroup_sum:
                collective_nodes.push_back(node.id);
                [[fallthrough]];
            case NodeKind::subgroup_size:
            case NodeKind::subgroup_lane_id:
            case NodeKind::dispatch_id:
            case NodeKind::dispatch_size:
            case NodeKind::thread_id:
            case NodeKind::threadgroup_id:
            case NodeKind::threadgroup_size:
                if (f.entry != EntryKind::compute) {
                    return std::unexpected(Error{.code = ErrorCode::invalid_program,
                                                 .message = "compute builtin used in a raster stage",
                                                 .location = node.location,
                                                 .node_id = node.id});
                }
                break;
            default: break;
        }
    }
    std::vector<bool> active(f.blocks.size(), false);
    const Statement *barrier = nullptr;
    const Statement *kernel_return = nullptr;
    for (const auto &block : f.blocks) {
        for (const auto &statement : block.statements) {
            if (statement.kind == StatementKind::barrier && barrier == nullptr) {
                barrier = &statement;
            }
            if (statement.kind == StatementKind::return_ && kernel_return == nullptr) {
                kernel_return = &statement;
            }
        }
    }
    const bool collective = !collective_nodes.empty();
    if ((barrier != nullptr || collective) && kernel_return != nullptr) {
        return std::unexpected(Error{
            .code = ErrorCode::divergent_barrier,
            .message = "early return is forbidden in kernels with barriers or subgroup collectives",
            .location = kernel_return->location,
        });
    }
    if (auto result = validate_block(f, f.entry_block, 0u, active); !result) {
        return result;
    }
    if (auto result = validate_node_graph(f); !result) { return result; }
    if (auto result = ScopeValidator{f}.run(collective_nodes); !result) { return result; }
    // Preserve the legacy flat-barrier path, and avoid allocating any dataflow
    // state for the overwhelmingly common barrier-free graphics kernels.
    if (!collective && (barrier == nullptr || !detail::has_nested_barriers(f))) return {};
    return UniformityValidator{f}.run();
}

} // namespace runes::ir
