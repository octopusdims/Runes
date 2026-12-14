#pragma once

namespace runes::detail {

template <typename Function, typename Node, typename Statement>
std::expected<void, Error>
ProgramRules<Function, Node, Statement>::validate_node_types(const Function &f, const Node &node) {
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
    case NodeKind::atomic_fetch_add:
        required_operands = 2u;
        break;
    case NodeKind::texture_sample_level:
        required_operands = node.index < f.parameters.size() && f.parameters[node.index].texture_count ? 3u : 2u;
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
        if (parameter() && parameter()->texture_count && !is_scalar(type_of_operand(2u), ScalarKind::u32))
            return fail("a texture table requires a UInt index");
        if (parameter() && !parameter()->texture_count && node.operands[2] != invalid_node)
            return fail("an ordinary texture cannot take a table index");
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

} // namespace runes::detail
