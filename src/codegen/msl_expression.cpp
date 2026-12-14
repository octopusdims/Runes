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

[[nodiscard]] std::string msl_type(runes::Type type) {
    std::string name;
    switch (type.scalar) {
    case runes::ScalarKind::void_:
        return "void";
    case runes::ScalarKind::bool_:
        name = "bool";
        break;
    case runes::ScalarKind::i32:
        name = "int";
        break;
    case runes::ScalarKind::u32:
        name = "uint";
        break;
    case runes::ScalarKind::f32:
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

std::string msl_storage_type(runes::Type type) { return type.is_aggregate() ? "uchar" : msl_type(type); }

// Packed values are only word aligned. Reconstruct columns explicitly rather
// than taking a potentially unaligned vector reference into constant memory.
static std::string dispatch_value(const ir::Node &node) {
    const auto t = node.type;
    const auto word = "runes_params.value" + std::to_string(node.index) + '[';
    std::string result;
    if (t.is_matrix()) result = msl_type(t) + '(';
    for (unsigned column = 0; column < t.columns; ++column) {
        if (column) result += ", ";
        const auto column_type = msl_type({t.scalar, t.lanes});
        if (t.is_bool()) result += column_type + '(';
        else if (t.scalar != ScalarKind::u32) result += "as_type<" + column_type + ">(";
        if (t.lanes > 1) result += msl_type({ScalarKind::u32, t.lanes}) + '(';
        for (unsigned lane = 0; lane < t.lanes; ++lane) {
            if (lane) result += ", ";
            const auto index = node.immediate[0] / 4u + column * t.column_stride() + lane;
            result += word + std::to_string(index) + ']';
        }
        if (t.lanes > 1) result += ')';
        if (t.scalar != ScalarKind::u32) result += ')';
    }
    if (t.is_matrix()) result += ')';
    return result;
}

const char *msl_texture_access_name(runes::ResourceAccess access, bool sampled) {
    switch (access) {
    case runes::ResourceAccess::read:
        return sampled ? "sample" : "read";
    case runes::ResourceAccess::write:
        return "write";
    case runes::ResourceAccess::read_write:
        return "read_write";
    }
    return "";
}

std::string msl_storage_reference(const ir::Function &function, std::uint32_t parameter, const std::string &index,
                                  runes::Type type, std::uint32_t offset) {
    const auto &p = function.parameters.at(parameter);
    const auto arg = "arg" + std::to_string(parameter);
    const bool uniform = p.kind == runes::ParameterKind::uniform;
    if (!p.element_type.is_aggregate()) return uniform ? arg : arg + '[' + index + ']';
    const auto address = uniform ? arg + " + " + std::to_string(offset)
                                 : arg + " + (" + index + ") * " + std::to_string(p.element_type.size_bytes()) + " + " +
                                       std::to_string(offset);
    const auto space = uniform ? "constant " : p.access == runes::ResourceAccess::read ? "device const " : "device ";
    if (type.is_bool()) type.scalar = runes::ScalarKind::u32;
    return "(*reinterpret_cast<" + std::string{space} + msl_type(type) + " *>(" + address + "))";
}

std::string msl_private_declarations(const ir::Function &function, std::size_t depth) {
    std::ostringstream out;
    const std::string indent(depth * 4u, ' ');
    for (std::size_t i = 0; i != function.private_allocations.size(); ++i) {
        const auto &allocation = function.private_allocations[i];
        out << indent << "thread " << msl_type(allocation.element_type) << " private" << i << '[' << allocation.count
            << "];\n";
    }
    return std::move(out).str();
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
    return std::move(out).str();
}

namespace {

[[nodiscard]] std::string binary_symbol(runes::BinaryOp op) {
    switch (op) {
    case runes::BinaryOp::add:
        return "+";
    case runes::BinaryOp::subtract:
        return "-";
    case runes::BinaryOp::multiply:
        return "*";
    case runes::BinaryOp::divide:
        return "/";
    case runes::BinaryOp::modulo:
        return "%";
    case runes::BinaryOp::equal:
        return "==";
    case runes::BinaryOp::not_equal:
        return "!=";
    case runes::BinaryOp::less:
        return "<";
    case runes::BinaryOp::less_equal:
        return "<=";
    case runes::BinaryOp::greater:
        return ">";
    case runes::BinaryOp::greater_equal:
        return ">=";
    case runes::BinaryOp::bit_and:
        return "&";
    case runes::BinaryOp::bit_or:
        return "|";
    case runes::BinaryOp::bit_xor:
        return "^";
    case runes::BinaryOp::logical_and:
        return "&&";
    case runes::BinaryOp::logical_or:
        return "||";
    case runes::BinaryOp::shift_left:
        return "<<";
    case runes::BinaryOp::shift_right:
        return ">>";
    }
    return "?";
}

[[nodiscard]] std::string component_name(std::uint32_t component) {
    constexpr std::string_view names = "xyzw";
    return std::string{names.substr(component < 4u ? component : 0u, 1u)};
}

} // namespace

std::string MslExpressions::temporary(runes::Type type, std::string expression, bool materialized) {
    auto name = "runes_expr" + std::to_string(_temporaries.size());
    _temporaries.push_back({type, name, materialized});
    _clauses << name << " = " << expression << ", ";
    return name;
}

std::string MslExpressions::strict_float_compare(runes::BinaryOp op, runes::Type type, std::string x, std::string y,
                                                 bool zero_left, bool zero_right) {
    using B = runes::BinaryOp;
    auto u = type, predicate = type;
    u.scalar = runes::ScalarKind::u32;
    predicate.scalar = runes::ScalarKind::bool_;
    const auto bits = [&](const std::string &value) {
        return temporary(u, "as_type<" + msl_type(u) + ">(" + value + ')');
    };
    // Native comparisons can flush inputs even under Metal's Safe/Precise
    // policy. Observe their bits, including subnormals, signed zeros and NaNs.
    if (zero_left || zero_right) {
        if (zero_left) {
            std::swap(x, y);
            if (op == B::less)
                op = B::greater;
            else if (op == B::less_equal)
                op = B::greater_equal;
            else if (op == B::greater)
                op = B::less;
            else if (op == B::greater_equal)
                op = B::less_equal;
        }
        const auto a = bits(x);
        const auto magnitude = temporary(u, '(' + a + " & 0x7fffffffu)");
        if (op == B::equal) return '(' + magnitude + " == 0u)";
        if (op == B::not_equal) return '(' + magnitude + " != 0u)";
        const auto offset = op == B::less || op == B::less_equal ? "0x80000001u" : "1u";
        const auto strict = "((" + a + " - " + offset + ") < 0x7f800000u)";
        if (op == B::less || op == B::greater) return strict;
        return '(' + strict + " | (" + magnitude + " == 0u))";
    }
    const auto a = bits(x), b = bits(y);
    const auto am = temporary(u, '(' + a + " & 0x7fffffffu)");
    const auto bm = temporary(u, '(' + b + " & 0x7fffffffu)");
    const auto ordered = temporary(predicate, '(' + am + " <= 0x7f800000u) & (" + bm + " <= 0x7f800000u)");
    const auto both_zero = temporary(predicate, "((" + am + " | " + bm + ") == 0u)");
    const auto equal = temporary(predicate, '(' + a + " == " + b + ") | " + both_zero);
    if (op == B::equal || op == B::not_equal) {
        const auto result = '(' + ordered + " & " + equal + ')';
        return op == B::equal ? result : '!' + result;
    }
    const auto key = [&](const std::string &value) {
        return temporary(u,
                         "select((" + value + " ^ 0x80000000u), ~" + value + ", (" + value + " & 0x80000000u) != 0u)");
    };
    auto left = key(a), right = key(b);
    if (op == B::greater || op == B::greater_equal) std::swap(left, right);
    const auto less = '(' + left + " < " + right + ')';
    const auto result =
        op == B::less || op == B::greater ? '(' + less + " & !" + both_zero + ')' : '(' + less + " | " + equal + ')';
    return '(' + ordered + " & " + result + ')';
}

std::string MslExpressions::constant(const ir::Node &node) {
    auto scalar = [&](std::uint32_t word) {
        std::ostringstream value;
        switch (node.type.scalar) {
        case runes::ScalarKind::bool_:
            value << (word != 0u ? "true" : "false");
            break;
        case runes::ScalarKind::i32:
            value << std::bit_cast<std::int32_t>(word);
            break;
        case runes::ScalarKind::u32:
            value << word << 'u';
            break;
        case runes::ScalarKind::f32:
            value << "as_type<float>(0x" << std::hex << std::setw(8) << std::setfill('0') << word << "u)";
            break;
        case runes::ScalarKind::void_:
            value << "0";
            break;
        }
        return std::move(value).str();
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
    return std::move(value).str();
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
        case runes::UnaryOp::negate:
            op = "-";
            break;
        case runes::UnaryOp::logical_not:
            op = "!";
            break;
        case runes::UnaryOp::bit_not:
            op = "~";
            break;
        }
        return '(' + op + reference(node.operands[0]) + ')';
    }
    case ir::NodeKind::binary: {
        const auto &left = _function.node(node.operands[0]);
        if (!_fast_math && left.type.scalar == runes::ScalarKind::f32 && node.type.is_bool()) {
            const auto is_zero = [](const ir::Node &operand) {
                if (operand.kind != ir::NodeKind::constant) return false;
                for (unsigned lane = 0; lane != operand.type.lanes; ++lane)
                    if ((operand.immediate[lane] & 0x7fffffffu) != 0u) return false;
                return true;
            };
            auto x = reference(node.operands[0]);
            auto y = reference(node.operands[1]);
            const auto is_normal_bound = [](const ir::Node &operand) {
                if (operand.kind != ir::NodeKind::constant || !operand.type.is_scalar()) return false;
                const auto magnitude = operand.immediate[0] & 0x7fffffffu;
                return magnitude >= 0x00800000u && magnitude <= 0x7f800000u;
            };
            // Flushing a subnormal dynamic input cannot change its relation to
            // a nonzero normal or infinite bound. Strict native NaN handling
            // remains required; zero/subnormal/NaN bounds keep the bit path.
            if (is_normal_bound(left) || is_normal_bound(_function.node(node.operands[1])))
                return '(' + x + ' ' + binary_symbol(node.binary) + ' ' + y + ')';
            return strict_float_compare(node.binary, left.type, std::move(x), std::move(y), is_zero(left),
                                        is_zero(_function.node(node.operands[1])));
        }
        if (node.binary == runes::BinaryOp::shift_left || node.binary == runes::BinaryOp::shift_right) {
            return '(' + reference(node.operands[0]) + ' ' + binary_symbol(node.binary) + " (" +
                   reference(node.operands[1]) + " & 31u))";
        }
        return '(' + reference(node.operands[0]) + ' ' + binary_symbol(node.binary) + ' ' +
               reference(node.operands[1]) + ')';
    }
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
        return std::move(value).str();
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
    case ir::NodeKind::uniform_read: {
        if (_function.parameters[node.index].kind == ParameterKind::value) return dispatch_value(node);
        auto result = msl_storage_reference(
            _function, node.index, node.kind == ir::NodeKind::buffer_read ? reference(node.operands[0]) : std::string{},
            node.type, node.immediate[0]);
        if (node.type.is_bool() && node.immediate[2]) result = msl_type(node.type) + '(' + result + ')';
        return result;
    }
    case ir::NodeKind::texture_size:
        return "arg" + std::to_string(node.index) + (node.immediate[0] == 0u ? ".get_width()" : ".get_height()");
    case ir::NodeKind::texture_read:
        return "arg" + std::to_string(node.index) + ".read(" + reference(node.operands[0]) + ')';
    case ir::NodeKind::texture_sample_level: {
        auto texture = "arg" + std::to_string(node.index);
        if (node.operands[2] != ir::invalid_node) texture += "[" + reference(node.operands[2]) + "]";
        return texture + ".sample(arg" + std::to_string(node.immediate[0]) + ", " +
               reference(node.operands[0]) + ", level(" + reference(node.operands[1]) + "))";
    }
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
        if (!_fast_math && node.type.is_bool() &&
            _function.node(node.operands[0]).type.scalar == runes::ScalarKind::f32)
            return strict_float_compare(runes::BinaryOp::not_equal, _function.node(node.operands[0]).type,
                                        reference(node.operands[0]), "0.0f", false, true);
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
        if (!_fast_math && (node.intrinsic == runes::IntrinsicOp::exp || node.intrinsic == runes::IntrinsicOp::exp2 ||
                            node.intrinsic == runes::IntrinsicOp::atan2)) {
            auto u = node.type;
            u.scalar = runes::ScalarKind::u32;
            const auto uint_type = msl_type(u), float_type = msl_type(node.type);
            const auto first = reference(node.operands[0]);
            const auto bits = temporary(u, "as_type<" + uint_type + ">(" + first + ')');
            if (node.intrinsic == runes::IntrinsicOp::atan2) {
                const auto second = reference(node.operands[1]);
                const auto second_bits = temporary(u, "as_type<" + uint_type + ">(" + second + ')');
                const auto native = temporary(node.type, "atan2(" + first + ", " + second + ')');
                // The default library observed on Apple M4 maps atan2(0, 0) to
                // NaN. Preserve finite accuracy, but construct the zero cases.
                const auto zero_result = "(select(" + uint_type + "(0u), " + uint_type + "(0x40490fdbu), (" +
                                         second_bits + " & 0x80000000u) != 0u) | (" + bits + " & 0x80000000u))";
                return "as_type<" + float_type + ">(select(as_type<" + uint_type + ">(" + native + "), " + zero_result +
                       ", ((" + bits + " | " + second_bits + ") & 0x7fffffffu) == 0u))";
            }
            const auto name = node.intrinsic == runes::IntrinsicOp::exp ? "exp" : "exp2";
            const auto native = temporary(node.type, std::string{name} + '(' + first + ')');
            const auto magnitude = temporary(u, '(' + bits + " & 0x7fffffffu)");
            const auto infinity_result =
                "select(" + uint_type + "(0u), " + uint_type + "(0x7f800000u), (" + bits + " & 0x80000000u) == 0u)";
            const auto exceptional =
                "select(" + infinity_result + ", (" + bits + " | 0x00400000u), " + magnitude + " > 0x7f800000u)";
            return "as_type<" + float_type + ">(select(as_type<" + uint_type + ">(" + native + "), " + exceptional +
                   ", " + magnitude + " >= 0x7f800000u))";
        }
        if (node.intrinsic == runes::IntrinsicOp::abs || node.intrinsic == runes::IntrinsicOp::ordered_min ||
            node.intrinsic == runes::IntrinsicOp::ordered_max) {
            auto u = node.type;
            u.scalar = runes::ScalarKind::u32;
            const auto a = "as_type<" + msl_type(u) + ">(" + reference(node.operands[0]) + ")";
            const auto am = "(" + a + " & 0x7fffffffu)";
            const auto cast = "as_type<" + msl_type(node.type) + ">";
            if (node.intrinsic == runes::IntrinsicOp::abs) return cast + "(" + am + ")";
            const auto b = "as_type<" + msl_type(u) + ">(" + reference(node.operands[1]) + ")";
            const auto bm = "(" + b + " & 0x7fffffffu)";
            const auto key = [](const std::string &v) {
                return "select((" + v + " ^ 0x80000000u), ~" + v + ", (" + v + " & 0x80000000u) != 0u)";
            };
            const auto compare =
                "(" + key(b) + (node.intrinsic == runes::IntrinsicOp::ordered_min ? " < " : " > ") + key(a) + ")";
            const auto ordered =
                "((" + am + " <= 0x7f800000u) & (" + bm + " <= 0x7f800000u) & ((" + am + " | " + bm + ") != 0u))";
            return cast + "(select(" + a + ", " + b + ", " + ordered + " & " + compare + "))";
        }
        std::string name;
        switch (node.intrinsic) {
        case runes::IntrinsicOp::sqrt:
            name = "sqrt";
            break;
        case runes::IntrinsicOp::sin:
            name = "sin";
            break;
        case runes::IntrinsicOp::cos:
            name = "cos";
            break;
        case runes::IntrinsicOp::floor:
            name = "floor";
            break;
        case runes::IntrinsicOp::atan2:
            name = "atan2";
            break;
        case runes::IntrinsicOp::acos:
            name = "acos";
            break;
        case runes::IntrinsicOp::exp:
            name = "exp";
            break;
        case runes::IntrinsicOp::pow:
            name = "pow";
            break;
        case runes::IntrinsicOp::exp2:
            name = "exp2";
            break;
        case runes::IntrinsicOp::log2:
            name = "log2";
            break;
        case runes::IntrinsicOp::fma:
            name = "fma";
            break;
        case runes::IntrinsicOp::isfinite:
            name = "isfinite";
            break;
        case runes::IntrinsicOp::abs:
        case runes::IntrinsicOp::ordered_min:
        case runes::IntrinsicOp::ordered_max:
            break;
        }
        auto value = name + '(' + reference(node.operands[0]);
        for (unsigned i = 1; i < runes::intrinsic_arity(node.intrinsic); ++i) {
            value += ", " + reference(node.operands[i]);
        }
        return value + ')';
    }
    }
    return "0";
}

std::string MslExpressions::reference(ir::NodeId id) {
    return _values.evaluate(id, [&] {
        auto value = emit_node(id);
        const auto &node = _function.node(id);
        if (node.kind != ir::NodeKind::constant && node.kind != ir::NodeKind::local &&
            node.kind != ir::NodeKind::atomic_fetch_add && node.kind != ir::NodeKind::subgroup_sum &&
            node.kind != ir::NodeKind::trace_closest && node.kind != ir::NodeKind::trace_occluded) {
            // Apple Metal can miscompile dynamic private float reads across complex
            // control flow, in both math modes. Materialize only this scalar load;
            // the array, index, surrounding arithmetic and shared IR stay unchanged.
            const bool materialized = node.kind == ir::NodeKind::private_read && node.type == runes::type_of<float>() &&
                                      _function.node(node.operands[0]).kind != ir::NodeKind::constant;
            value = temporary(node.type, std::move(value), materialized);
        }
        return value;
    });
}

std::string MslExpressions::expression(ir::NodeId id) {
    _clauses.str({});
    _clauses.clear();
    auto result = reference(id);
    const auto clauses = _clauses.view();
    if (clauses.empty()) {
        return result;
    }
    std::string expression;
    expression.reserve(clauses.size() + result.size() + 2u);
    expression += '(';
    expression.append(clauses);
    expression += result;
    expression += ')';
    return expression;
}

std::string MslExpressions::declarations(std::size_t depth) const {
    std::ostringstream out;
    for (const auto &[type, name, materialized] : _temporaries) {
        out << std::string(depth * 4, ' ') << (materialized ? "volatile " : "") << msl_type(type) << ' ' << name
            << ";\n";
    }
    return std::move(out).str();
}

} // namespace runes::codegen::detail
