#include "msl_expression.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <iomanip>
#include <limits>

namespace runes::codegen::detail {

std::string MslLocals::declarations(std::size_t depth) const {
    const auto count = std::count(_used.begin(), _used.end(), true);
    if (count == 0) {
        return {};
    }
    const std::string indent(depth * 4u, ' ');
    constexpr auto id_digits = std::numeric_limits<ir::NodeId>::digits10 + 1u;
    std::string out;
    // A value type is at most "float4x4", followed by " v", the id and "{};\n".
    out.reserve(static_cast<std::size_t>(count) * (indent.size() + 14u + id_digits));
    for (std::size_t id = 0; id < _used.size(); ++id) {
        if (_used[id]) {
            char digits[id_digits];
            const auto number = std::to_chars(digits, digits + id_digits, static_cast<ir::NodeId>(id));
            out.append(indent);
            out.append(msl_type(_function.nodes[id].type));
            out.append(" v");
            out.append(digits, number.ptr);
            out.append("{};\n");
        }
    }
    return out;
}

[[nodiscard]] std::string msl_type(ir::Type type) {
    std::string name;
    switch (type.scalar) {
    case ir::ScalarKind::void_:
        return "void";
    case ir::ScalarKind::bool_:
        name = "bool";
        break;
    case ir::ScalarKind::i32:
        name = "int";
        break;
    case ir::ScalarKind::u32:
        name = "uint";
        break;
    case ir::ScalarKind::f32:
        name = "float";
        break;
    }
    if (type.lanes > 1u) {
        name += std::to_string(type.lanes);
    }
    if (type.columns > 1u) {
        name += 'x' + std::to_string(type.columns);
    }
    return name;
}

std::string msl_private_declarations(const ir::Function &function, std::size_t depth) {
    std::ostringstream out;
    const std::string indent(depth * 4u, ' ');
    for (std::size_t i = 0; i != function.private_allocations.size(); ++i) {
        const auto &allocation = function.private_allocations[i];
        out << indent << "thread " << msl_type(allocation.element_type) << " private" << i << '[' << allocation.count
            << "];\n";
    }
    return out.str();
}

std::string msl_private_initialization(const ir::Function &function, std::size_t depth) {
    std::ostringstream out;
    const std::string indent(depth * 4u, ' ');
    for (std::size_t i = 0; i != function.private_allocations.size(); ++i) {
        const auto &allocation = function.private_allocations[i];
        // Apple M4's compiler can miscompile aggregate zero initialization
        // followed by a fully unrolled write loop. Keep zero initialization
        // explicit and rolled; user loops and exact storage extents are unchanged.
        const auto index = "runes_private_init" + std::to_string(i);
        out << indent << "#pragma clang loop unroll(disable)\n"
            << indent << "for (uint " << index << " = 0u; " << index << " < " << allocation.count << "u; ++" << index
            << ") {\n"
            << indent << "    private" << i << '[' << index << "] = " << msl_type(allocation.element_type) << "{};\n"
            << indent << "}\n";
    }
    return out.str();
}

namespace {

[[nodiscard]] std::string binary_symbol(ir::BinaryOp op) {
    switch (op) {
    case ir::BinaryOp::add:
        return "+";
    case ir::BinaryOp::subtract:
        return "-";
    case ir::BinaryOp::multiply:
        return "*";
    case ir::BinaryOp::divide:
        return "/";
    case ir::BinaryOp::modulo:
        return "%";
    case ir::BinaryOp::equal:
        return "==";
    case ir::BinaryOp::not_equal:
        return "!=";
    case ir::BinaryOp::less:
        return "<";
    case ir::BinaryOp::less_equal:
        return "<=";
    case ir::BinaryOp::greater:
        return ">";
    case ir::BinaryOp::greater_equal:
        return ">=";
    case ir::BinaryOp::bit_and:
        return "&";
    case ir::BinaryOp::bit_or:
        return "|";
    case ir::BinaryOp::bit_xor:
        return "^";
    case ir::BinaryOp::logical_and:
        return "&&";
    case ir::BinaryOp::logical_or:
        return "||";
    case ir::BinaryOp::shift_left:
        return "<<";
    case ir::BinaryOp::shift_right:
        return ">>";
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
        case ir::ScalarKind::bool_:
            value << (word != 0u ? "true" : "false");
            break;
        case ir::ScalarKind::i32:
            value << std::bit_cast<std::int32_t>(word);
            break;
        case ir::ScalarKind::u32:
            value << word << 'u';
            break;
        case ir::ScalarKind::f32:
            value << "as_type<float>(0x" << std::hex << std::setw(8) << std::setfill('0') << word << "u)";
            break;
        case ir::ScalarKind::void_:
            value << "0";
            break;
        }
        return value.str();
    };
    if (node.type.lanes == 1u) {
        return scalar(node.immediate[0]);
    }
    std::ostringstream value;
    value << msl_type(node.type) << '(';
    for (std::uint8_t i = 0; i < node.type.lanes; ++i) {
        if (i != 0u) {
            value << ", ";
        }
        value << scalar(node.immediate[i]);
    }
    value << ')';
    return value.str();
}

std::string MslExpressions::emit_node(ir::NodeId id) {
    const auto &node = _function.node(id);
    switch (node.kind) {
    case ir::NodeKind::constant:
        return constant(node);
    case ir::NodeKind::local:
        return "v" + std::to_string(node.id);
    case ir::NodeKind::unary: {
        std::string op;
        switch (node.unary) {
        case ir::UnaryOp::negate:
            op = "-";
            break;
        case ir::UnaryOp::logical_not:
            op = "!";
            break;
        case ir::UnaryOp::bit_not:
            op = "~";
            break;
        }
        return '(' + op + reference(node.operands[0]) + ')';
    }
    case ir::NodeKind::binary:
        if (node.binary == ir::BinaryOp::shift_left || node.binary == ir::BinaryOp::shift_right) {
            return '(' + reference(node.operands[0]) + ' ' + binary_symbol(node.binary) + " (" +
                   reference(node.operands[1]) + " & 31u))";
        }
        return '(' + reference(node.operands[0]) + ' ' + binary_symbol(node.binary) + ' ' +
               reference(node.operands[1]) + ')';
    case ir::NodeKind::construct: {
        std::ostringstream value;
        value << msl_type(node.type) << '(';
        for (std::uint32_t i = 0; i < node.immediate[0]; ++i) {
            if (i != 0u) {
                value << ", ";
            }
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
    case ir::NodeKind::subgroup_size:
        return "runes_subgroup_size";
    case ir::NodeKind::subgroup_lane_id:
        return "runes_subgroup_lane_id";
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
        if (_stage_input) {
            return _stage_input(node);
        }
        _error = Error{.code = ErrorCode::unsupported,
                       .message = "stage input requires a raster interface",
                       .location = node.location,
                       .node_id = node.id};
        return "0";
    case ir::NodeKind::vertex_id:
        return "runes_vertex_id";
    case ir::NodeKind::instance_id:
        return "runes_instance_id";
    case ir::NodeKind::aggregate_extract:
    case ir::NodeKind::aggregate_insert:
        _error = Error{.code = ErrorCode::invalid_program,
                       .message = "aggregate operation was not legalized",
                       .location = node.location,
                       .node_id = node.id};
        return "0";
    case ir::NodeKind::buffer_size:
        return "runes_params.buffer_sizes[" + std::to_string(node.index) + "]";
    case ir::NodeKind::buffer_read:
        return "arg" + std::to_string(node.index) + '[' + reference(node.operands[0]) + ']';
    case ir::NodeKind::uniform_read:
        return "arg" + std::to_string(node.index);
    case ir::NodeKind::texture_size:
        return "arg" + std::to_string(node.index) + (node.immediate[0] == 0u ? ".get_width()" : ".get_height()");
    case ir::NodeKind::texture_read:
        return "arg" + std::to_string(node.index) + ".read(" + reference(node.operands[0]) + ')';
    case ir::NodeKind::texture_sample_level:
        return "arg" + std::to_string(node.index) + ".sample(arg" + std::to_string(node.immediate[0]) + ", " +
               reference(node.operands[0]) + ", level(" + reference(node.operands[1]) + "))";
    case ir::NodeKind::private_read:
        return "private" + std::to_string(node.index) + '[' + reference(node.operands[0]) + ']';
    case ir::NodeKind::shared_read: {
        auto value = "shared" + std::to_string(node.index) + '[' + reference(node.operands[0]) + ']';
        return node.type.is_bool() ? msl_type(node.type) + '(' + value + ')' : value;
    }
    case ir::NodeKind::subgroup_sum:
    case ir::NodeKind::atomic_fetch_add:
        return "v" + std::to_string(node.id);
    case ir::NodeKind::cast:
        return msl_type(node.type) + '(' + reference(node.operands[0]) + ')';
    case ir::NodeKind::trace_closest:
        return "runes_trace" + std::to_string(node.id) + ".hit";
    case ir::NodeKind::trace_occluded:
        return "v" + std::to_string(node.id);
    case ir::NodeKind::trace_result: {
        constexpr std::array fields{"t", "instance_index", "primitive_index", "barycentrics"};
        return "runes_trace" + std::to_string(node.operands[0]) + '.' + fields[node.index];
    }
    case ir::NodeKind::bitcast:
        return "as_type<" + msl_type(node.type) + ">(" + reference(node.operands[0]) + ')';
    case ir::NodeKind::intrinsic: {
        if (node.intrinsic == ir::IntrinsicOp::abs || node.intrinsic == ir::IntrinsicOp::ordered_min ||
            node.intrinsic == ir::IntrinsicOp::ordered_max) {
            auto u = node.type;
            u.scalar = ir::ScalarKind::u32;
            const auto a = "as_type<" + msl_type(u) + ">(" + reference(node.operands[0]) + ")";
            const auto am = "(" + a + " & 0x7fffffffu)";
            const auto cast = "as_type<" + msl_type(node.type) + ">";
            if (node.intrinsic == ir::IntrinsicOp::abs) return cast + "(" + am + ")";
            const auto b = "as_type<" + msl_type(u) + ">(" + reference(node.operands[1]) + ")";
            const auto bm = "(" + b + " & 0x7fffffffu)";
            const auto key = [](const std::string &v) {
                return "select((" + v + " ^ 0x80000000u), ~" + v + ", (" + v + " & 0x80000000u) != 0u)";
            };
            const auto compare =
                "(" + key(b) + (node.intrinsic == ir::IntrinsicOp::ordered_min ? " < " : " > ") + key(a) + ")";
            const auto ordered =
                "((" + am + " <= 0x7f800000u) & (" + bm + " <= 0x7f800000u) & ((" + am + " | " + bm + ") != 0u))";
            return cast + "(select(" + a + ", " + b + ", " + ordered + " & " + compare + "))";
        }
        std::string name;
        switch (node.intrinsic) {
        case ir::IntrinsicOp::sqrt:
            name = "sqrt";
            break;
        case ir::IntrinsicOp::sin:
            name = "sin";
            break;
        case ir::IntrinsicOp::cos:
            name = "cos";
            break;
        case ir::IntrinsicOp::floor:
            name = "floor";
            break;
        case ir::IntrinsicOp::atan2:
            name = "atan2";
            break;
        case ir::IntrinsicOp::acos:
            name = "acos";
            break;
        case ir::IntrinsicOp::exp:
            name = "exp";
            break;
        case ir::IntrinsicOp::pow:
            name = "pow";
            break;
        case ir::IntrinsicOp::exp2:
            name = "exp2";
            break;
        case ir::IntrinsicOp::log2:
            name = "log2";
            break;
        case ir::IntrinsicOp::fma:
            name = "fma";
            break;
        case ir::IntrinsicOp::isfinite:
            name = "isfinite";
            break;
        case ir::IntrinsicOp::abs:
        case ir::IntrinsicOp::ordered_min:
        case ir::IntrinsicOp::ordered_max:
            break;
        }
        auto value = name + '(' + reference(node.operands[0]);
        for (unsigned i = 1; i < ir::intrinsic_arity(node.intrinsic); ++i) {
            value += ", " + reference(node.operands[i]);
        }
        return value + ')';
    }
    }
    return "0";
}

std::string MslExpressions::reference(ir::NodeId id) {
    if (auto found = _values.find(id); found != _values.end()) {
        return found->second;
    }
    auto value = emit_node(id);
    const auto &node = _function.node(id);
    if (node.kind != ir::NodeKind::constant && node.kind != ir::NodeKind::local &&
        node.kind != ir::NodeKind::atomic_fetch_add && node.kind != ir::NodeKind::subgroup_sum &&
        node.kind != ir::NodeKind::trace_closest && node.kind != ir::NodeKind::trace_occluded) {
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
    if (clauses.empty()) {
        return result;
    }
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
