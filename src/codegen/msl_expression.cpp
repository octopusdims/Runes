#include "msl_expression.hpp"
#include <bit>
#include <iomanip>

namespace runes::codegen::detail {

MslIfFusion::MslIfFusion(const ir::Function &function)
    : _function{function}, _references(function.nodes.size()) {
    const auto count = [&](ir::NodeId id) {
        // Unreachable blocks need not have validated statement operands.
        if (id < _references.size()) { ++_references[id]; }
    };
    // Count the whole graph conservatively, including unreachable references.
    // Assignment targets count too: removing their declaration would be invalid.
    for (const auto &node : function.nodes) {
        for (auto operand : node.operands) { count(operand); }
    }
    for (const auto &block : function.blocks) {
        for (const auto &statement : block.statements) {
            for (std::size_t i = 0; i < statement.operands.size(); ++i) {
                if (statement.kind == ir::StatementKind::declare_local && i == 0u) {
                    continue;
                }
                count(statement.operands[i]);
            }
        }
    }
}

ir::NodeId MslIfFusion::initializer(const ir::Statement &declaration,
                                   const ir::Statement &next) const {
    if (declaration.kind != ir::StatementKind::declare_local ||
        next.kind != ir::StatementKind::if_ ||
        declaration.operands[1] == ir::invalid_node) {
        return ir::invalid_node;
    }
    const auto local = declaration.operands[0];
    if (next.operands[0] != local || _references[local] != 1u ||
        _function.node(local).type != ir::type_of<bool>()) {
        return ir::invalid_node;
    }
    return declaration.operands[1];
}

[[nodiscard]] std::string msl_type(ir::Type type) {
    std::string name;
    switch (type.scalar) {
        case ir::ScalarKind::void_: return "void";
        case ir::ScalarKind::bool_: name = "bool"; break;
        case ir::ScalarKind::i32: name = "int"; break;
        case ir::ScalarKind::u32: name = "uint"; break;
        case ir::ScalarKind::f32: name = "float"; break;
    }
    if (type.lanes > 1u) { name += std::to_string(type.lanes); }
    if (type.columns > 1u) { name += 'x' + std::to_string(type.columns); }
    return name;
}

namespace {

[[nodiscard]] std::string binary_symbol(ir::BinaryOp op) {
    switch (op) {
        case ir::BinaryOp::add: return "+";
        case ir::BinaryOp::subtract: return "-";
        case ir::BinaryOp::multiply: return "*";
        case ir::BinaryOp::divide: return "/";
        case ir::BinaryOp::modulo: return "%";
        case ir::BinaryOp::equal: return "==";
        case ir::BinaryOp::not_equal: return "!=";
        case ir::BinaryOp::less: return "<";
        case ir::BinaryOp::less_equal: return "<=";
        case ir::BinaryOp::greater: return ">";
        case ir::BinaryOp::greater_equal: return ">=";
        case ir::BinaryOp::bit_and: return "&";
        case ir::BinaryOp::bit_or: return "|";
        case ir::BinaryOp::bit_xor: return "^";
        case ir::BinaryOp::logical_and: return "&&";
        case ir::BinaryOp::logical_or: return "||";
    }
    return "?";
}

[[nodiscard]] std::string component_name(std::uint32_t component) {
    constexpr std::string_view names = "xyzw";
    return std::string{names.substr(component < 4u ? component : 0u, 1u)};
}

} // namespace

std::string MslExpressions::constant(const ir::Node &node) {
    auto scalar = [&](std::uint32_t word) {
        std::ostringstream value;
        switch (node.type.scalar) {
            case ir::ScalarKind::bool_: value << (word != 0u ? "true" : "false"); break;
            case ir::ScalarKind::i32:
                value << std::bit_cast<std::int32_t>(word); break;
            case ir::ScalarKind::u32: value << word << 'u'; break;
            case ir::ScalarKind::f32:
                value << "as_type<float>(0x" << std::hex << std::setw(8)
                      << std::setfill('0') << word << "u)";
                break;
            case ir::ScalarKind::void_: value << "0"; break;
        }
        return value.str();
    };
    if (node.type.lanes == 1u) { return scalar(node.immediate[0]); }
    std::ostringstream value;
    value << msl_type(node.type) << '(';
    for (std::uint8_t i = 0; i < node.type.lanes; ++i) {
        if (i != 0u) { value << ", "; }
        value << scalar(node.immediate[i]);
    }
    value << ')';
    return value.str();
}

std::string MslExpressions::emit_node(ir::NodeId id) {
    const auto &node = _function.node(id);
    switch (node.kind) {
        case ir::NodeKind::constant: return constant(node);
        case ir::NodeKind::local: return "v" + std::to_string(node.id);
        case ir::NodeKind::unary: {
            std::string op;
            switch (node.unary) {
                case ir::UnaryOp::negate: op = "-"; break;
                case ir::UnaryOp::logical_not: op = "!"; break;
                case ir::UnaryOp::bit_not: op = "~"; break;
            }
            return '(' + op + reference(node.operands[0]) + ')';
        }
        case ir::NodeKind::binary:
            return '(' + reference(node.operands[0]) + ' ' +
                   binary_symbol(node.binary) + ' ' + reference(node.operands[1]) + ')';
        case ir::NodeKind::construct: {
            std::ostringstream value;
            value << msl_type(node.type) << '(';
            for (std::uint32_t i = 0; i < node.immediate[0]; ++i) {
                if (i != 0u) { value << ", "; }
                value << reference(node.operands[i]);
            }
            value << ')';
            return value.str();
        }
        case ir::NodeKind::extract:
            if (_function.node(node.operands[0]).type.is_matrix()) {
                return reference(node.operands[0]) + '[' + std::to_string(node.index) + ']';
            }
            return reference(node.operands[0]) + '.' + component_name(node.index);
        case ir::NodeKind::dispatch_id:
            return "runes_dispatch_id." + component_name(node.index);
        case ir::NodeKind::dispatch_size:
            return "runes_params.dispatch_size." + component_name(node.index);
        case ir::NodeKind::thread_id:
            return "runes_thread_id." + component_name(node.index);
        case ir::NodeKind::threadgroup_id:
            return "runes_threadgroup_id." + component_name(node.index);
        case ir::NodeKind::threadgroup_size:
            return "runes_threadgroup_size." + component_name(node.index);
        case ir::NodeKind::stage_input:
            if (_stage_input) { return _stage_input(node); }
            _error = Error{.code = ErrorCode::unsupported,
                           .message = "stage input requires a raster interface",
                           .location = node.location, .node_id = node.id};
            return "0";
        case ir::NodeKind::vertex_id: return "runes_vertex_id";
        case ir::NodeKind::instance_id: return "runes_instance_id";
        case ir::NodeKind::buffer_size:
            return "runes_params.buffer_sizes[" + std::to_string(node.index) + "]";
        case ir::NodeKind::buffer_read:
            return "arg" + std::to_string(node.index) + '[' +
                   reference(node.operands[0]) + ']';
        case ir::NodeKind::uniform_read:
            return "arg" + std::to_string(node.index);
        case ir::NodeKind::texture_size:
            return "arg" + std::to_string(node.index) +
                   (node.immediate[0] == 0u ? ".get_width()" : ".get_height()");
        case ir::NodeKind::texture_read:
            return "arg" + std::to_string(node.index) + ".read(" +
                   reference(node.operands[0]) + ')';
        case ir::NodeKind::texture_sample_level:
            return "arg" + std::to_string(node.index) + ".sample(arg" +
                   std::to_string(node.immediate[0]) + ", " +
                   reference(node.operands[0]) + ", level(" +
                   reference(node.operands[1]) + "))";
        case ir::NodeKind::private_read:
            return "private" + std::to_string(node.index) + '[' +
                   reference(node.operands[0]) + ']';
        case ir::NodeKind::shared_read:
            return "shared" + std::to_string(node.index) + '[' +
                   reference(node.operands[0]) + ']';
        case ir::NodeKind::atomic_fetch_add:
            return "v" + std::to_string(node.id);
        case ir::NodeKind::cast:
            return msl_type(node.type) + '(' + reference(node.operands[0]) + ')';
    }
    return "0";
}


std::string MslExpressions::reference(ir::NodeId id) {
    if (auto found = _values.find(id); found != _values.end()) { return found->second; }
    auto value = emit_node(id);
    const auto &node = _function.node(id);
    if (node.kind != ir::NodeKind::constant && node.kind != ir::NodeKind::local &&
        node.kind != ir::NodeKind::atomic_fetch_add) {
        auto name = "runes_expr" + std::to_string(_temporaries.size());
        _temporaries.emplace_back(node.type, name);
        _clauses << name << " = " << value << ", ";
        value = std::move(name);
    }
    _values.emplace(id, value);
    return value;
}

std::string MslExpressions::expression(ir::NodeId id) {
    _values.clear();
    _clauses.str({});
    _clauses.clear();
    auto result = reference(id);
    auto clauses = _clauses.str();
    if (clauses.empty()) { return result; }
    return '(' + clauses + result + ')';
}

std::string MslExpressions::declarations(std::size_t depth) const {
    std::ostringstream out;
    for (const auto &[type, name] : _temporaries) {
        out << std::string(depth * 4, ' ') << msl_type(type) << ' ' << name << ";\n";
    }
    return out.str();
}

} // namespace runes::codegen::detail
