#pragma once

#include <runes/core/program.hpp>
#include <runes/error.hpp>
#include <bit>
#include <functional>
#include <limits>
#include <optional>
#include <span>

namespace runes::detail {

// Representation-independent operation contracts, instantiated privately by
// each representation. Neither AST nor IR needs to include the other layer.
template <typename Function, typename Node, typename Statement> struct ProgramRules {
    using NodeId = std::uint32_t;
    using NodeKind = decltype(Node::kind);
    using StatementKind = decltype(Statement::kind);
    static constexpr NodeId invalid_node = ~NodeId{0};
    static constexpr std::uint32_t invalid_block = ~std::uint32_t{0};

    static bool valid_layout(const DataLayout &layout, unsigned depth = 0) noexcept {
        constexpr auto limit = std::numeric_limits<std::uint32_t>::max();
        if (depth > 256 || layout.size == 0 || layout.size > limit || layout.alignment == 0 || layout.alignment > 16 ||
            (layout.alignment & (layout.alignment - 1)) != 0)
            return false;
        if (!layout.is_aggregate()) {
            if (layout.kind > DataKind::f32 || !layout.name.empty() || !layout.fields.empty() || layout.element ||
                layout.extent || layout.lanes < 1 || layout.lanes > 4 || layout.columns < 1 || layout.columns > 4)
                return false;
            if (layout.columns > 1 && (layout.kind != DataKind::f32 || layout.columns != layout.lanes)) return false;
            const auto stride = std::size_t(layout.lanes == 3 ? 4 : layout.lanes) * 4;
            return layout.size == stride * layout.columns && layout.alignment == (layout.columns > 1 ? 16 : stride) &&
                   layout.scalar_count == std::size_t(layout.lanes) * layout.columns;
        }
        if (layout.lanes != 1 || layout.columns != 1) return false;
        if (layout.kind == DataKind::array) {
            if (!layout.element || !layout.extent || !layout.fields.empty() || !layout.name.empty() ||
                !valid_layout(*layout.element, depth + 1) || layout.extent > limit / layout.element->size)
                return false;
            return layout.size == layout.element->size * layout.extent &&
                   layout.alignment == layout.element->alignment &&
                   layout.scalar_count == layout.element->scalar_count * layout.extent;
        }
        if (layout.element || layout.extent || layout.name.empty() ||
            (layout.fields.empty() && layout.name != "runes::Tuple"))
            return false;
        std::size_t size = 0, alignment = 4, components = 0;
        for (const auto &field : layout.fields) {
            if (!field.type || !valid_layout(*field.type, depth + 1)) return false;
            const auto &type = *field.type;
            alignment = std::max(alignment, type.alignment);
            if (size > limit - (type.alignment - 1)) return false;
            size = (size + type.alignment - 1) / type.alignment * type.alignment;
            if (field.offset != size || type.size > limit - size) return false;
            size += type.size;
            components += type.scalar_count;
        }
        if (size > limit - (alignment - 1)) return false;
        size = size ? (size + alignment - 1) / alignment * alignment : 4;
        return layout.size == size && layout.alignment == alignment && layout.scalar_count == components;
    }

    [[nodiscard]] static std::expected<void, Error> validate_node_types(const Function &f, const Node &node) {
        const auto fail = [&](std::string message) -> std::expected<void, Error> {
            return std::unexpected(Error{.code = ErrorCode::type_mismatch,
                                         .message = std::move(message),
                                         .location = node.location,
                                         .node_id = node.id});
        };
        if (node.immutable && node.kind != NodeKind::local)
            return fail("immutable definition metadata requires a local node");
        if (!valid_value_type(node.type)) {
            return fail("IR node has an invalid value type");
        }

        std::uint32_t required_operands = 0u;
        switch (node.kind) {
        case NodeKind::trace_closest:
        case NodeKind::trace_occluded:
            required_operands = 3u;
            if (node.operands[3] != invalid_node) {
                return fail("ray trace has unexpected operands");
            }
            break;
        case NodeKind::subgroup_sum:
        case NodeKind::trace_result:
            required_operands = 1u;
            for (std::size_t i = 1; i < node.operands.size(); ++i) {
                if (node.operands[i] != invalid_node) {
                    return fail("trace projection has unexpected operands");
                }
            }
            break;
        case NodeKind::intrinsic:
            required_operands = intrinsic_arity(node.intrinsic);
            if (!required_operands) {
                return fail("unknown math intrinsic");
            }
            for (std::size_t i = required_operands; i < node.operands.size(); ++i) {
                if (node.operands[i] != invalid_node) {
                    return fail("math intrinsic has unexpected operands");
                }
            }
            break;
        case NodeKind::bitcast:
            required_operands = 1u;
            for (std::size_t i = 1; i < node.operands.size(); ++i) {
                if (node.operands[i] != invalid_node) {
                    return fail("bitcast has unexpected operands");
                }
            }
            break;
        case NodeKind::unary:
        case NodeKind::cast:
        case NodeKind::extract:
        case NodeKind::aggregate_extract:
        case NodeKind::buffer_read:
        case NodeKind::texture_read:
        case NodeKind::private_read:
        case NodeKind::shared_read:
            required_operands = 1u;
            break;
        case NodeKind::binary:
        case NodeKind::aggregate_insert:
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
        default:
            break;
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

        const auto type_of_operand = [&](std::size_t index) { return f.node(node.operands[index]).type; };
        const auto parameter = [&]() -> const Parameter * {
            return node.index < f.parameters.size() ? &f.parameters[node.index] : nullptr;
        };

        if (node.type.is_aggregate() && node.kind != NodeKind::constant && node.kind != NodeKind::local &&
            node.kind != NodeKind::aggregate_extract && node.kind != NodeKind::aggregate_insert &&
            node.kind != NodeKind::buffer_read && node.kind != NodeKind::uniform_read &&
            node.kind != NodeKind::private_read)
            return fail("operation does not accept an aggregate result");
        switch (node.kind) {
        case NodeKind::constant:
            if (node.type.is_aggregate()) {
                for (auto word : node.immediate)
                    if (word != 0) return fail("aggregate constants must be zero initialized");
                break;
            }
            if (node.type.storage_scalar_count() > node.immediate.size() || node.type.is_matrix()) {
                return fail("constants must fit the scalar/vector immediate representation");
            }
            break;
        case NodeKind::local:
            break;
        case NodeKind::aggregate_extract:
        case NodeKind::aggregate_insert: {
            const auto aggregate = type_of_operand(0);
            if (!aggregate.is_aggregate() || node.index >= aggregate.aggregate->member_count())
                return fail("aggregate field index is invalid");
            const auto field = type_from_layout(aggregate.aggregate->member_type(node.index));
            if (node.kind == NodeKind::aggregate_extract ? node.type != field
                                                         : node.type != aggregate || type_of_operand(1) != field)
                return fail("aggregate field type does not match its declaration");
            for (std::size_t i = required_operands; i < node.operands.size(); ++i)
                if (node.operands[i] != invalid_node) return fail("aggregate field operation has unexpected operands");
            break;
        }
        case NodeKind::unary: {
            const auto operand = type_of_operand(0u);
            if (operand != node.type) {
                return fail("unary result type must match its operand");
            }
            if (node.unary == UnaryOp::logical_not && !is_scalar(operand, ScalarKind::bool_)) {
                return fail("logical not requires a scalar bool");
            }
            if (node.unary == UnaryOp::negate && operand.is_bool()) {
                return fail("numeric negation does not accept bool values");
            }
            if (node.unary == UnaryOp::bit_not && (!operand.is_integer() || operand.is_matrix())) {
                return fail("bitwise not requires an integer scalar or vector");
            }
            break;
        }
        case NodeKind::binary: {
            const auto lhs = type_of_operand(0u);
            const auto rhs = type_of_operand(1u);
            if (lhs != rhs) {
                return fail("binary operands must have identical types");
            }
            if ((node.binary == BinaryOp::shift_left || node.binary == BinaryOp::shift_right) &&
                !is_scalar(lhs, ScalarKind::u32)) {
                return fail("masked shifts require u32 scalar operands");
            }
            const auto comparison = node.binary == BinaryOp::equal || node.binary == BinaryOp::not_equal ||
                                    node.binary == BinaryOp::less || node.binary == BinaryOp::less_equal ||
                                    node.binary == BinaryOp::greater || node.binary == BinaryOp::greater_equal;
            const auto logical = node.binary == BinaryOp::logical_and || node.binary == BinaryOp::logical_or;
            const auto bitwise =
                node.binary == BinaryOp::bit_and || node.binary == BinaryOp::bit_or || node.binary == BinaryOp::bit_xor;
            if (comparison) {
                if (!is_scalar(node.type, ScalarKind::bool_) || !lhs.is_scalar()) {
                    return fail("v0.1 comparisons require scalar operands and return bool");
                }
                if (lhs.is_bool() && node.binary != BinaryOp::equal && node.binary != BinaryOp::not_equal) {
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
                if ((node.binary == BinaryOp::modulo || bitwise) && (!lhs.is_integer() || lhs.is_matrix())) {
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
            const auto expected = field == TraceResultKind::distance      ? type_of<float>()
                                  : field == TraceResultKind::barycentric ? type_of<float2>()
                                                                          : type_of<std::uint32_t>();
            if (node.type != expected) {
                return fail("trace projection result type does not match its field");
            }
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
            if (node.intrinsic == IntrinsicOp::isfinite) {
                result.scalar = ScalarKind::bool_;
            }
            if (node.type != result) {
                return fail("math intrinsic result type does not match its operation and operand shape");
            }
            break;
        }
        case NodeKind::bitcast: {
            const auto source = type_of_operand(0u);
            if (source.is_aggregate() || source.is_bool() || node.type.is_bool() || source.is_matrix() ||
                node.type.is_matrix() || source.lanes != node.type.lanes) {
                return fail("bitcasts preserve shape and require f32/i32/u32 scalar or vector types");
            }
            break;
        }
        case NodeKind::cast: {
            const auto source = type_of_operand(0u);
            if (source.is_aggregate() || source.lanes != node.type.lanes || source.columns != node.type.columns ||
                source.is_matrix()) {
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
                    if (!is_vector(type_of_operand(i), node.type.scalar, node.type.lanes)) {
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
                if (node.index >= aggregate.lanes || !is_scalar(node.type, aggregate.scalar)) {
                    return fail("vector extract index or result type is invalid");
                }
            } else if (aggregate.is_matrix()) {
                if (node.index >= aggregate.columns || !is_vector(node.type, aggregate.scalar, aggregate.lanes)) {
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
        case NodeKind::stage_input:
            break;
        case NodeKind::buffer_size:
            if (!is_scalar(node.type, ScalarKind::u32)) {
                return fail("buffer size must have type u32");
            }
            break;
        case NodeKind::buffer_read:
            if (parameter() != nullptr && (!storage_member(parameter()->element_type, node.type, node.immediate[0]) ||
                                           !is_scalar(type_of_operand(0u), ScalarKind::u32))) {
                return fail("buffer read index or result type does not match its parameter");
            }
            [[fallthrough]];
        case NodeKind::uniform_read:
            if (parameter() != nullptr) {
                const auto component = storage_component(parameter()->element_type, node.type, node.immediate[0]);
                const bool field = parameter()->element_type.is_aggregate() && !node.type.is_aggregate();
                if (!component || node.immediate[1] != *component || node.immediate[2] != std::uint32_t(field) ||
                    node.immediate[3] != 0)
                    return fail("storage read field metadata does not match its parameter");
            }
            break;
        case NodeKind::texture_size:
            if (!is_scalar(node.type, ScalarKind::u32) || node.immediate[0] >= 2u) {
                return fail("texture extent query must select x or y and return u32");
            }
            break;
        case NodeKind::texture_read:
            if (parameter() != nullptr &&
                (node.type != parameter()->element_type || !is_vector(type_of_operand(0u), ScalarKind::u32, 2u))) {
                return fail("texture read requires uint2 coordinates and a matching result type");
            }
            break;
        case NodeKind::texture_sample_level:
            if (parameter() != nullptr &&
                (node.type != parameter()->element_type || !is_vector(type_of_operand(0u), ScalarKind::f32, 2u) ||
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
            if (node.index < f.private_allocations.size()) {
                const auto root = f.private_allocations[node.index].element_type;
                const auto component = storage_component(root, node.type, node.immediate[0]);
                const bool field = root.is_aggregate() && !node.type.is_aggregate();
                if (!component || !is_scalar(type_of_operand(0u), ScalarKind::u32) || node.immediate[1] != *component ||
                    node.immediate[2] != std::uint32_t(field) || node.immediate[3] != 0)
                    return fail("private array read has an invalid index or field metadata");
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
                (node.type != parameter()->element_type || !is_scalar(type_of_operand(0u), ScalarKind::u32) ||
                 type_of_operand(1u) != node.type)) {
                return fail("atomic add index or value type does not match its parameter");
            }
            break;
        }
        return {};
    }

    [[nodiscard]] static std::expected<void, Error> validate_statement_types(const Function &f,
                                                                             const Statement &statement) {
        const auto fail = [&](ErrorCode code, std::string message,
                              NodeId node = invalid_node) -> std::expected<void, Error> {
            return std::unexpected(Error{
                .code = code,
                .message = std::move(message),
                .location = statement.location,
                .node_id = node == invalid_node ? std::numeric_limits<std::uint32_t>::max() : node,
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
        case StatementKind::for_:
            required_operands = 4u;
            break;
        default:
            break;
        }
        for (std::uint32_t i = 0u; i < required_operands; ++i) {
            if (statement.operands[i] == invalid_node || statement.operands[i] >= f.nodes.size()) {
                return fail(ErrorCode::invalid_program, "IR statement is missing a required operand");
            }
        }
        const auto structured = statement.kind == StatementKind::if_ || statement.kind == StatementKind::for_ ||
                                statement.kind == StatementKind::while_ || statement.kind == StatementKind::loop ||
                                statement.kind == StatementKind::tile_dot;
        if (structured && statement.body == invalid_block) {
            return fail(ErrorCode::invalid_control_flow, "structured control flow is missing its body block");
        }

        const auto operand_type = [&](std::size_t index) { return f.node(statement.operands[index]).type; };
        switch (statement.kind) {
        case StatementKind::tile_dot: {
            if (f.entry != EntryKind::compute || statement.index >= f.tile_dots.size())
                return fail(ErrorCode::invalid_program, "tile dot has no valid compute descriptor");
            const auto &dot = f.tile_dots[statement.index];
            const auto valid_shared = [&](std::uint32_t id, std::uint64_t count) {
                return id < f.shared_allocations.size() && f.shared_allocations[id].element_type == type_of<float>() &&
                       f.shared_allocations[id].count >= count;
            };
            if (!dot.m || !dot.n || !dot.k || !dot.group_size ||
                !valid_shared(dot.shared_a, std::uint64_t(dot.m) * dot.k) ||
                !valid_shared(dot.shared_b, std::uint64_t(dot.k) * dot.n) ||
                dot.private_output >= f.private_allocations.size() ||
                f.private_allocations[dot.private_output].element_type != type_of<float>() ||
                f.private_allocations[dot.private_output].count <
                    (std::uint64_t(dot.m) * dot.n + dot.group_size - 1) / dot.group_size)
                return fail(ErrorCode::invalid_program, "tile dot descriptor exceeds its storage");
            if (statement.else_body != invalid_block)
                return fail(ErrorCode::invalid_control_flow, "tile dot cannot have an alternate body");
            break;
        }
        case StatementKind::declare_local:
            if (f.node(statement.operands[0]).kind != NodeKind::local) {
                return fail(ErrorCode::type_mismatch, "local declaration must reference a local node",
                            statement.operands[0]);
            }
            if (statement.operands[1] != invalid_node && operand_type(0u) != operand_type(1u)) {
                return fail(ErrorCode::type_mismatch, "local initializer type does not match its declaration",
                            statement.operands[1]);
            }
            if (f.node(statement.operands[0]).immutable && statement.operands[1] == invalid_node)
                return fail(ErrorCode::invalid_program, "immutable definition requires an initializer",
                            statement.operands[0]);
            break;
        case StatementKind::assign_local:
            if (!local_reference(f, statement.operands[0]) || operand_type(0u) != operand_type(1u)) {
                return fail(ErrorCode::type_mismatch, "local assignment types do not match", statement.operands[1]);
            }
            break;
        case StatementKind::buffer_write:
            if (statement.index < f.parameters.size() && f.parameters[statement.index].kind == ParameterKind::buffer &&
                (!is_scalar(operand_type(0u), ScalarKind::u32) ||
                 !storage_member(f.parameters[statement.index].element_type, operand_type(1u),
                                 statement.byte_offset))) {
                return fail(ErrorCode::type_mismatch, "buffer write index or value type is invalid",
                            statement.operands[1]);
            }
            break;
        case StatementKind::texture_write:
            if (statement.index < f.parameters.size() && f.parameters[statement.index].kind == ParameterKind::texture &&
                (!is_vector(operand_type(0u), ScalarKind::u32, 2u) ||
                 operand_type(1u) != f.parameters[statement.index].element_type)) {
                return fail(ErrorCode::type_mismatch, "texture write requires uint2 coordinates and a matching value",
                            statement.operands[1]);
            }
            break;
        case StatementKind::private_write:
            if (statement.index < f.private_allocations.size() &&
                (!is_scalar(operand_type(0u), ScalarKind::u32) ||
                 !storage_member(f.private_allocations[statement.index].element_type, operand_type(1u),
                                 statement.byte_offset))) {
                return fail(ErrorCode::type_mismatch, "private array write index or value type is invalid",
                            statement.operands[1]);
            }
            break;
        case StatementKind::shared_write:
            if (statement.index < f.shared_allocations.size() &&
                (!is_scalar(operand_type(0u), ScalarKind::u32) ||
                 operand_type(1u) != f.shared_allocations[statement.index].element_type)) {
                return fail(ErrorCode::type_mismatch, "shared array write index or value type is invalid",
                            statement.operands[1]);
            }
            break;
        case StatementKind::set_position:
            if (operand_type(0u) != type_of<float4>()) {
                return fail(ErrorCode::type_mismatch, "vertex position must have type float4", statement.operands[0]);
            }
            break;
        case StatementKind::set_color:
            if (statement.index != 0u || operand_type(0u) != type_of<float4>()) {
                return fail(ErrorCode::type_mismatch, "v0.1 color output must be float4 attachment zero",
                            statement.operands[0]);
            }
            break;
        case StatementKind::return_:
            if (statement.operands[0] != invalid_node) {
                return fail(ErrorCode::type_mismatch, "entry points cannot return a value", statement.operands[0]);
            }
            break;
        case StatementKind::if_:
        case StatementKind::while_:
            if (!is_scalar(operand_type(0u), ScalarKind::bool_)) {
                return fail(ErrorCode::type_mismatch, "control-flow condition must be a scalar bool",
                            statement.operands[0]);
            }
            break;
        case StatementKind::for_:
            if (f.node(statement.operands[0]).kind != NodeKind::local ||
                !is_scalar(operand_type(0u), ScalarKind::u32) || !is_scalar(operand_type(1u), ScalarKind::u32) ||
                !is_scalar(operand_type(2u), ScalarKind::u32) || !is_scalar(operand_type(3u), ScalarKind::u32)) {
                return fail(ErrorCode::type_mismatch, "for loop induction and bounds must have type u32");
            }
            if (f.node(statement.operands[3]).kind != NodeKind::constant ||
                f.node(statement.operands[3]).immediate[0] == 0u) {
                return fail(ErrorCode::invalid_control_flow, "v0.1 requires a positive compile-time for-loop step",
                            statement.operands[3]);
            }
            if (f.node(statement.operands[0]).immutable)
                return fail(ErrorCode::invalid_program, "for induction requires mutable storage",
                            statement.operands[0]);
            break;
        default:
            break;
        }
        return {};
    }

    static bool storage_has_fields(Type type) {
        if (!type.scalar_count()) return false;
        if (type.is_aggregate())
            for (std::size_t i = 0; i < type.aggregate->member_count(); ++i)
                if (!storage_has_fields(type_from_layout(type.aggregate->member_type(i)))) return false;
        return true;
    }

    [[nodiscard]] static std::expected<void, Error> validate_resource_metadata(const Function &f) {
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

    [[nodiscard]] static std::expected<void, Error> validate_node_resources(const Function &f, const Node &node) {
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
            if (node.index >= f.parameters.size() || f.parameters[node.index].kind != ParameterKind::uniform) {
                return std::unexpected(Error{.code = ErrorCode::invalid_binding,
                                             .message = "uniform read uses a non-uniform parameter",
                                             .location = node.location,
                                             .node_id = node.id});
            }
            break;
        case NodeKind::texture_size:
            if (node.index >= f.parameters.size() || f.parameters[node.index].kind != ParameterKind::texture) {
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

    [[nodiscard]] static std::expected<void, Error> validate_statement_resources(const Function &f,
                                                                                 const Statement &stmt) {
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

    [[nodiscard]] static constexpr bool valid_value_type(Type type) noexcept {
        if (type.is_aggregate()) {
            return type.scalar == ScalarKind::void_ && type.lanes == 1 && type.columns == 1 &&
                   type.aggregate->is_aggregate() && type.aggregate->size > 0 &&
                   type.aggregate->size <= std::numeric_limits<std::uint32_t>::max() && valid_layout(*type.aggregate);
        }
        if (type.is_void() || type.scalar > ScalarKind::f32 || type.lanes == 0u || type.lanes > 4u ||
            type.columns == 0u || type.columns > 4u) {
            return false;
        }
        if (type.columns == 1u) {
            return true;
        }
        return type.scalar == ScalarKind::f32 && type.lanes == type.columns && type.lanes >= 2u;
    }

    [[nodiscard]] static inline bool local_reference(const Function &f, NodeId id) {
        for (std::size_t depth = 0; id < f.nodes.size() && depth < f.nodes.size(); ++depth) {
            const auto &node = f.node(id);
            if (node.kind == NodeKind::local) return !node.immutable;
            if (node.kind != NodeKind::aggregate_extract) return false;
            id = node.operands[0];
        }
        return false;
    }

    [[nodiscard]] static constexpr bool is_scalar(Type type, ScalarKind scalar) noexcept {
        return type.scalar == scalar && type.is_scalar();
    }

    [[nodiscard]] static constexpr bool is_vector(Type type, ScalarKind scalar, std::uint8_t lanes) noexcept {
        return type.scalar == scalar && type.columns == 1u && type.lanes == lanes;
    }
};

} // namespace runes::detail
