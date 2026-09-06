#include <runes/ir.hpp>

#include <bit>
#include <functional>
#include <iomanip>
#include <sstream>
#include <stdexcept>

namespace runes {

std::string Error::describe() const {
    std::ostringstream out;
    if (!location.file.empty()) {
        out << location.file << ':' << location.line << ':' << location.column << ": ";
    }
    out << message;
    if (node_id != std::numeric_limits<std::uint32_t>::max()) {
        out << " [node %" << node_id << ']';
    }
    return out.str();
}

} // namespace runes

namespace runes::ir {

std::string Type::to_string() const {
    std::string base;
    switch (scalar) {
        case ScalarKind::void_: base = "void"; break;
        case ScalarKind::bool_: base = "bool"; break;
        case ScalarKind::i32: base = "i32"; break;
        case ScalarKind::u32: base = "u32"; break;
        case ScalarKind::f32: base = "f32"; break;
    }
    if (lanes > 1u) { base += 'x' + std::to_string(lanes); }
    if (columns > 1u) { base += 'x' + std::to_string(columns); }
    return base;
}

std::size_t Type::size_bytes() const {
    if (is_void()) { return 0u; }
    // Runes' canonical word-based storage ABI pads three-lane vectors to four.
    // Backends adapt their native types to this ABI; it is not a claim about every GPU ABI.
    const auto storage_lanes = lanes == 3u ? 4u : lanes;
    return static_cast<std::size_t>(storage_lanes) * columns * sizeof(std::uint32_t);
}

const Node &Function::node(NodeId id) const {
    if (id >= nodes.size()) { throw std::out_of_range{"invalid Runes node id"}; }
    return nodes[id];
}

Node &Function::node(NodeId id) {
    if (id >= nodes.size()) { throw std::out_of_range{"invalid Runes node id"}; }
    return nodes[id];
}

const Block &Function::block(BlockId id) const {
    if (id >= blocks.size()) { throw std::out_of_range{"invalid Runes block id"}; }
    return blocks[id];
}

Block &Function::block(BlockId id) {
    if (id >= blocks.size()) { throw std::out_of_range{"invalid Runes block id"}; }
    return blocks[id];
}

namespace {

[[nodiscard]] std::string_view node_kind_name(NodeKind kind) {
    switch (kind) {
        case NodeKind::constant: return "const";
        case NodeKind::local: return "local";
        case NodeKind::unary: return "unary";
        case NodeKind::binary: return "binary";
        case NodeKind::cast: return "cast";
        case NodeKind::construct: return "construct";
        case NodeKind::extract: return "extract";
        case NodeKind::dispatch_id: return "dispatch_id";
        case NodeKind::dispatch_size: return "dispatch_size";
        case NodeKind::thread_id: return "thread_id";
        case NodeKind::threadgroup_id: return "threadgroup_id";
        case NodeKind::threadgroup_size: return "threadgroup_size";
        case NodeKind::stage_input: return "stage_input";
        case NodeKind::vertex_id: return "vertex_id";
        case NodeKind::instance_id: return "instance_id";
        case NodeKind::buffer_size: return "buffer_size";
        case NodeKind::buffer_read: return "buffer_read";
        case NodeKind::uniform_read: return "uniform_read";
        case NodeKind::texture_size: return "texture_size";
        case NodeKind::texture_read: return "texture_read";
        case NodeKind::texture_sample_level: return "texture_sample_level";
        case NodeKind::private_read: return "private_read";
        case NodeKind::shared_read: return "shared_read";
        case NodeKind::atomic_fetch_add: return "atomic_fetch_add";
    }
    return "unknown";
}

[[nodiscard]] std::string_view statement_kind_name(StatementKind kind) {
    switch (kind) {
        case StatementKind::declare_local: return "declare";
        case StatementKind::assign_local: return "assign";
        case StatementKind::buffer_write: return "buffer_write";
        case StatementKind::texture_write: return "texture_write";
        case StatementKind::private_write: return "private_write";
        case StatementKind::shared_write: return "shared_write";
        case StatementKind::set_position: return "set_position";
        case StatementKind::set_varying: return "set_varying";
        case StatementKind::set_color: return "set_color";
        case StatementKind::if_: return "if";
        case StatementKind::for_: return "for";
        case StatementKind::while_: return "while";
        case StatementKind::loop: return "loop";
        case StatementKind::break_: return "break";
        case StatementKind::continue_: return "continue";
        case StatementKind::return_: return "return";
        case StatementKind::barrier: return "barrier";
        case StatementKind::expression: return "expression";
    }
    return "unknown";
}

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
                            statement.kind == StatementKind::loop;
    if (structured && statement.body == invalid_block) {
        return fail(ErrorCode::invalid_control_flow,
                    "structured control flow is missing its body block");
    }

    const auto operand_type = [&](std::size_t index) {
        return f.node(statement.operands[index]).type;
    };
    switch (statement.kind) {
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
               bool top_level, std::vector<bool> &active) {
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
        if (stmt.kind == StatementKind::barrier &&
            (f.entry != EntryKind::compute || !top_level)) {
            active[id] = false;
            return std::unexpected(Error{
                .code = f.entry == EntryKind::compute
                            ? ErrorCode::divergent_barrier : ErrorCode::invalid_program,
                .message = f.entry == EntryKind::compute
                               ? "v0.1 requires threadgroup barriers at kernel top level"
                               : "barriers are only valid in compute kernels",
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
        if (stmt.kind == StatementKind::buffer_write) {
            if (stmt.index >= f.parameters.size() ||
                f.parameters[stmt.index].kind != ParameterKind::buffer ||
                f.parameters[stmt.index].access == Access::read) {
                active[id] = false;
                return std::unexpected(Error{.code = ErrorCode::invalid_binding,
                                             .message = "buffer write violates its resource contract",
                                             .location = stmt.location});
            }
        }
        if (stmt.kind == StatementKind::texture_write) {
            if (stmt.index >= f.parameters.size() ||
                f.parameters[stmt.index].kind != ParameterKind::texture ||
                f.parameters[stmt.index].access == Access::read) {
                active[id] = false;
                return std::unexpected(Error{.code = ErrorCode::invalid_binding,
                                             .message = "texture write violates its resource contract",
                                             .location = stmt.location});
            }
        }
        if (stmt.kind == StatementKind::private_write &&
            stmt.index >= f.private_allocations.size()) {
            active[id] = false;
            return std::unexpected(Error{.code = ErrorCode::invalid_program,
                                         .message = "private array index is invalid",
                                         .location = stmt.location});
        }
        if (stmt.kind == StatementKind::shared_write &&
            stmt.index >= f.shared_allocations.size()) {
            active[id] = false;
            return std::unexpected(Error{.code = ErrorCode::invalid_program,
                                         .message = "shared array index is invalid",
                                         .location = stmt.location});
        }
        const auto nested_loop_depth = loop_depth +
            (stmt.kind == StatementKind::for_ || stmt.kind == StatementKind::while_ ||
             stmt.kind == StatementKind::loop ? 1u : 0u);
        if (stmt.body != invalid_block) {
            if (auto result = validate_block(f, stmt.body, nested_loop_depth,
                                             false, active); !result) {
                active[id] = false;
                return result;
            }
        }
        if (stmt.else_body != invalid_block) {
            if (auto result = validate_block(f, stmt.else_body, loop_depth,
                                             false, active); !result) {
                active[id] = false;
                return result;
            }
        }
    }
    active[id] = false;
    return {};
}

} // namespace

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
    for (std::size_t i = 0; i < f.parameters.size(); ++i) {
        const auto &parameter = f.parameters[i];
        if ((parameter.kind == ParameterKind::sampler &&
             !parameter.element_type.is_void()) ||
            (parameter.kind != ParameterKind::sampler &&
             !valid_value_type(parameter.element_type))) {
            return std::unexpected(Error{.code = ErrorCode::type_mismatch,
                                         .message = "resource parameter has an invalid element type"});
        }
        if (parameter.kind == ParameterKind::sampler &&
            parameter.access != Access::read) {
            return std::unexpected(Error{.code = ErrorCode::invalid_binding,
                                         .message = "sampler parameters are read-only"});
        }
        if (parameter.kind == ParameterKind::uniform &&
            parameter.access != Access::read) {
            return std::unexpected(Error{.code = ErrorCode::invalid_binding,
                                         .message = "uniform parameters are read-only"});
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
        if (f.entry != EntryKind::compute) {
            return std::unexpected(Error{.code = ErrorCode::invalid_program,
                                         .message = "shared memory is only valid in compute kernels"});
        }
    }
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
                    !node.type.is_scalar() || !node.type.is_integer()) {
                    return std::unexpected(Error{
                        .code = ErrorCode::invalid_binding,
                        .message = "atomic operation requires a read-write i32/u32 buffer",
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
                if (node.index >= f.shared_allocations.size() ||
                    f.entry != EntryKind::compute) {
                    return std::unexpected(Error{.code = ErrorCode::invalid_program,
                                                 .message = "shared read has an invalid allocation",
                                                 .location = node.location,
                                                 .node_id = node.id});
                }
                break;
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
    if (barrier != nullptr && kernel_return != nullptr) {
        return std::unexpected(Error{
            .code = ErrorCode::divergent_barrier,
            .message = "v0.1 forbids early return in kernels that use a barrier",
            .location = kernel_return->location,
        });
    }
    if (auto result = validate_block(f, f.entry_block, 0u, true, active); !result) {
        return result;
    }
    return {};
}

std::string dump(const Function &f) {
    std::ostringstream out;
    const auto entry = f.entry == EntryKind::compute ? "compute" :
                       f.entry == EntryKind::vertex ? "vertex" : "fragment";
    out << "func @" << f.name << " [" << entry;
    if (f.entry == EntryKind::compute) {
        out << static_cast<unsigned>(f.dimensions) << 'd';
    }
    out << "](";
    for (std::size_t i = 0; i < f.parameters.size(); ++i) {
        if (i != 0u) { out << ", "; }
        const auto kind = f.parameters[i].kind == ParameterKind::buffer ? "buffer" :
                          f.parameters[i].kind == ParameterKind::texture ? "texture" :
                          f.parameters[i].kind == ParameterKind::sampler ? "sampler" : "uniform";
        const auto access = f.parameters[i].access == Access::read ? "read" :
                            f.parameters[i].access == Access::write ? "write" : "read_write";
        out << '%' << i << ": " << kind << '<' << f.parameters[i].element_type.to_string()
            << "," << access << '>';
    }
    out << ") {\n";
    for (std::size_t i = 0; i < f.private_allocations.size(); ++i) {
        out << "  private @" << i << " : "
            << f.private_allocations[i].element_type.to_string() << '['
            << f.private_allocations[i].count << "]\n";
    }
    for (std::size_t i = 0; i < f.shared_allocations.size(); ++i) {
        out << "  shared @" << i << " : "
            << f.shared_allocations[i].element_type.to_string() << '['
            << f.shared_allocations[i].count << "]\n";
    }
    for (const auto &node : f.nodes) {
        out << "  %" << node.id << " : " << node.type.to_string() << " = " << node_kind_name(node.kind);
        for (auto operand : node.operands) {
            if (operand != invalid_node) { out << " %" << operand; }
        }
        if (node.kind == NodeKind::constant) {
            out << " [bits=";
            for (std::size_t i = 0; i < node.type.storage_scalar_count() && i < 4u; ++i) {
                if (i != 0u) { out << ','; }
                out << node.immediate[i];
            }
            out << ']';
        }
        if (node.kind == NodeKind::unary) {
            out << " [op=" << static_cast<unsigned>(node.unary) << ']';
        }
        if (node.kind == NodeKind::binary) {
            out << " [op=" << static_cast<unsigned>(node.binary) << ']';
        }
        if (node.kind == NodeKind::construct) {
            out << " [count=" << node.immediate[0] << ']';
        }
        if (node.kind == NodeKind::extract || node.kind == NodeKind::dispatch_id ||
            node.kind == NodeKind::dispatch_size || node.kind == NodeKind::thread_id ||
            node.kind == NodeKind::threadgroup_id || node.kind == NodeKind::threadgroup_size ||
            node.kind == NodeKind::stage_input) {
            out << " [index=" << node.index << ']';
        }
        if (node.kind == NodeKind::buffer_read || node.kind == NodeKind::buffer_size ||
            node.kind == NodeKind::uniform_read ||
            node.kind == NodeKind::texture_read || node.kind == NodeKind::texture_size ||
            node.kind == NodeKind::texture_sample_level ||
            node.kind == NodeKind::atomic_fetch_add) {
            out << " [arg=" << node.index << ']';
        }
        if (node.kind == NodeKind::private_read) { out << " [private=" << node.index << ']'; }
        if (node.kind == NodeKind::shared_read) { out << " [shared=" << node.index << ']'; }
        if (node.kind == NodeKind::texture_sample_level) {
            out << " [sampler=" << node.immediate[0] << ']';
        }
        out << '\n';
    }
    for (const auto &block : f.blocks) {
        out << "  ^bb" << block.id << ":\n";
        for (const auto &stmt : block.statements) {
            out << "    " << statement_kind_name(stmt.kind);
            for (auto operand : stmt.operands) {
                if (operand != invalid_node) { out << " %" << operand; }
            }
            if (stmt.body != invalid_block) { out << " ^bb" << stmt.body; }
            if (stmt.else_body != invalid_block) { out << " else ^bb" << stmt.else_body; }
            if (stmt.kind == StatementKind::buffer_write) { out << " [arg=" << stmt.index << ']'; }
            if (stmt.kind == StatementKind::texture_write) { out << " [arg=" << stmt.index << ']'; }
            if (stmt.kind == StatementKind::private_write) { out << " [private=" << stmt.index << ']'; }
            if (stmt.kind == StatementKind::shared_write) { out << " [shared=" << stmt.index << ']'; }
            if (stmt.kind == StatementKind::set_varying ||
                stmt.kind == StatementKind::set_color) {
                out << " [location=" << stmt.index << ']';
            }
            out << '\n';
        }
    }
    out << "}\n";
    return out.str();
}

std::uint64_t stable_hash(const Function &f) {
    // Hash explicit fields, never object padding, source locations or formatted text.
    // Fixed-width little-endian encoding keeps the result independent of host ABI
    // and locale; lengths delimit variable-sized sequences.
    std::uint64_t hash = 14695981039346656037ull;
    const auto byte = [&](std::uint8_t value) {
        hash ^= value;
        hash *= 1099511628211ull;
    };
    const auto integer = [&]<std::unsigned_integral T>(T value) {
        for (std::size_t i = 0; i < sizeof(T); ++i) {
            byte(static_cast<std::uint8_t>(value));
            value >>= 8u;
        }
    };
    const auto type = [&](Type value) {
        byte(static_cast<std::uint8_t>(value.scalar));
        byte(value.lanes);
        byte(value.columns);
    };
    integer(static_cast<std::uint64_t>(f.name.size()));
    for (const auto c : f.name) { byte(static_cast<std::uint8_t>(c)); }
    byte(static_cast<std::uint8_t>(f.entry));
    byte(f.dimensions);
    integer(f.entry_block);

    integer(static_cast<std::uint64_t>(f.parameters.size()));
    for (const auto &parameter : f.parameters) {
        byte(static_cast<std::uint8_t>(parameter.kind));
        type(parameter.element_type);
        byte(static_cast<std::uint8_t>(parameter.access));
    }
    const auto allocations = [&](const auto &values) {
        integer(static_cast<std::uint64_t>(values.size()));
        for (const auto &allocation : values) {
            type(allocation.element_type);
            integer(allocation.count);
        }
    };
    allocations(f.private_allocations);
    allocations(f.shared_allocations);

    integer(static_cast<std::uint64_t>(f.nodes.size()));
    for (const auto &node : f.nodes) {
        integer(node.id);
        byte(static_cast<std::uint8_t>(node.kind));
        type(node.type);
        for (const auto operand : node.operands) { integer(operand); }
        for (const auto value : node.immediate) { integer(value); }
        integer(node.index);
        byte(static_cast<std::uint8_t>(node.unary));
        byte(static_cast<std::uint8_t>(node.binary));
    }
    integer(static_cast<std::uint64_t>(f.blocks.size()));
    for (const auto &block : f.blocks) {
        integer(block.id);
        integer(static_cast<std::uint64_t>(block.statements.size()));
        for (const auto &statement : block.statements) {
            byte(static_cast<std::uint8_t>(statement.kind));
            for (const auto operand : statement.operands) { integer(operand); }
            integer(statement.body);
            integer(statement.else_body);
            integer(statement.index);
        }
    }
    return hash;
}

} // namespace runes::ir
