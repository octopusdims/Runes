#pragma once

namespace runes::detail {

template <typename Function, typename Node, typename Statement>
std::expected<void, Error>
ProgramRules<Function, Node, Statement>::validate_statement_types(const Function &f, const Statement &statement) {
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

} // namespace runes::detail
