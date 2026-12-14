#include "spirv_generator.hpp"
#include "ir/uniformity.hpp"
#include <algorithm>
#include <bit>
#include <iomanip>
#include <stdexcept>

namespace runes::codegen::detail {

std::string SpirvGenerator::result(const std::string &op, const std::string &tid, const std::string &operands) {
    auto n = id();
    body << n << " = " << op << ' ' << tid << ' ' << operands << '\n';
    return n;
}

std::string SpirvGenerator::value(const std::string &op, T t, const std::string &operands) {
    auto n = result(op, type(t), operands);
    if (!options.fast_math && t.scalar == S::f32 &&
        (op == "OpFAdd" || op == "OpFSub" || op == "OpFMul" || op == "OpFDiv" || op.starts_with("OpMatrixTimes")))
        annotations << "OpDecorate " << n << " NoContraction\n";
    return n;
}

std::string SpirvGenerator::extract(T t, const std::string &v, unsigned component) {
    return value("OpCompositeExtract", t, v + ' ' + std::to_string(component));
}

std::string SpirvGenerator::load(T t, const std::string &p) { return value("OpLoad", t, p); }

std::string SpirvGenerator::cast(T from, T to, const std::string &v) {
    if (from == to) return v;
    if (to.is_bool() && from.scalar == S::f32 && !options.fast_math)
        return strict_float_compare(runes::BinaryOp::not_equal, from, v, constant(0u, from));
    if (to.is_bool())
        return value(from.scalar == S::f32 ? "OpFUnordNotEqual" : "OpINotEqual", to, v + ' ' + zero(type(from)));
    if (from.is_bool())
        return value("OpSelect", to,
                     v + ' ' + constant(to.scalar == S::f32 ? 0x3f800000u : 1u, to) + ' ' + zero(type(to)));
    const char *op = "OpBitcast";
    if (from.scalar == S::f32)
        op = to.scalar == S::i32 ? "OpConvertFToS" : "OpConvertFToU";
    else if (to.scalar == S::f32)
        op = from.scalar == S::i32 ? "OpConvertSToF" : "OpConvertUToF";
    return value(op, to, v);
}

std::string SpirvGenerator::add(const std::string &a, std::uint32_t b) {
    return b ? value("OpIAdd", u32, a + ' ' + constant(b)) : a;
}

std::string SpirvGenerator::strict_float_compare(runes::BinaryOp op, T t, const std::string &x, const std::string &y) {
    using B = runes::BinaryOp;
    T u = t, predicate = t;
    u.scalar = S::u32;
    predicate.scalar = S::bool_;
    // Floating comparisons may flush subnormal operands even when ordinary
    // arithmetic preserves them. Bit ordering makes the strict DSL predicate
    // independent of native denormal modes and expression sharing.
    for (const auto &[key, name] : matching_constants(t, x, y)) {
        if (key.first != t || (name != x && name != y)) continue;
        const auto magnitude = key.second & 0x7fffffffu;
        if (t.is_scalar() && magnitude >= 0x00800000u && magnitude <= 0x7f800000u) {
            // A subnormal input and either signed zero have the same ordering
            // against this bound, even when native comparisons flush inputs.
            const char *native = nullptr;
            switch (op) {
            case B::equal:
                native = "OpFOrdEqual";
                break;
            case B::not_equal:
                native = "OpFUnordNotEqual";
                break;
            case B::less:
                native = "OpFOrdLessThan";
                break;
            case B::less_equal:
                native = "OpFOrdLessThanEqual";
                break;
            case B::greater:
                native = "OpFOrdGreaterThan";
                break;
            case B::greater_equal:
                native = "OpFOrdGreaterThanEqual";
                break;
            default:
                break;
            }
            if (native) return value(native, predicate, x + ' ' + y);
        }
        if (magnitude != 0u) continue;
        auto operation = op;
        if (name == x) {
            if (op == B::less)
                operation = B::greater;
            else if (op == B::less_equal)
                operation = B::greater_equal;
            else if (op == B::greater)
                operation = B::less;
            else if (op == B::greater_equal)
                operation = B::less_equal;
        }
        const auto bits = value("OpBitcast", u, name == x ? y : x);
        const auto absolute = value("OpBitwiseAnd", u, bits + ' ' + constant(0x7fffffffu, u));
        const auto is_zero = [&] { return value("OpIEqual", predicate, absolute + ' ' + constant(0u, u)); };
        if (operation == B::equal) return is_zero();
        if (operation == B::not_equal) return value("OpINotEqual", predicate, absolute + ' ' + constant(0u, u));
        const bool negative = operation == B::less || operation == B::less_equal;
        const auto shifted = value("OpISub", u, bits + ' ' + constant(negative ? 0x80000001u : 1u, u));
        const auto strict = value("OpULessThan", predicate, shifted + ' ' + constant(0x7f800000u, u));
        if (operation == B::less || operation == B::greater) return strict;
        return value("OpLogicalOr", predicate, strict + ' ' + is_zero());
    }
    const auto a = value("OpBitcast", u, x), b = value("OpBitcast", u, y);
    const auto mask = constant(0x7fffffffu, u), infinity = constant(0x7f800000u, u);
    const auto am = value("OpBitwiseAnd", u, a + ' ' + mask), bm = value("OpBitwiseAnd", u, b + ' ' + mask);
    const auto ordered = value("OpLogicalAnd", predicate,
                               value("OpULessThanEqual", predicate, am + ' ' + infinity) + ' ' +
                                   value("OpULessThanEqual", predicate, bm + ' ' + infinity));
    const auto both_zero = value("OpIEqual", predicate, value("OpBitwiseOr", u, am + ' ' + bm) + ' ' + constant(0u, u));
    const auto equal = value("OpLogicalOr", predicate, value("OpIEqual", predicate, a + ' ' + b) + ' ' + both_zero);
    if (op == B::equal || op == B::not_equal) {
        const auto result = value("OpLogicalAnd", predicate, ordered + ' ' + equal);
        return op == B::equal ? result : value("OpLogicalNot", predicate, result);
    }
    const auto ordered_key = [&](const std::string &bits) {
        const auto negative = value("OpUGreaterThanEqual", predicate, bits + ' ' + constant(0x80000000u, u));
        const auto flip =
            value("OpSelect", u, negative + ' ' + constant(0xffffffffu, u) + ' ' + constant(0x80000000u, u));
        return value("OpBitwiseXor", u, bits + ' ' + flip);
    };
    auto left = ordered_key(a), right = ordered_key(b);
    if (op == B::greater || op == B::greater_equal) std::swap(left, right);
    const auto less = value("OpULessThan", predicate, left + ' ' + right);
    const auto result = op == B::less || op == B::greater
                            ? value("OpLogicalAnd", predicate, less + ' ' + value("OpLogicalNot", predicate, both_zero))
                            : value("OpLogicalOr", predicate, less + ' ' + equal);
    return value("OpLogicalAnd", predicate, ordered + ' ' + result);
}

std::string SpirvGenerator::binary(runes::BinaryOp op, T a, T b, T out, std::string x, std::string y) {
    using B = runes::BinaryOp;
    if (op == B::multiply && (a.is_matrix() || b.is_matrix())) {
        if (a.is_matrix() && b.is_matrix()) return value("OpMatrixTimesMatrix", out, x + ' ' + y);
        if (a.is_matrix() && b.is_vector()) return value("OpMatrixTimesVector", out, x + ' ' + y);
        if (a.is_vector() && b.is_matrix()) return value("OpVectorTimesMatrix", out, x + ' ' + y);
        if (!a.is_matrix()) std::swap(x, y);
        return value("OpMatrixTimesScalar", out, x + ' ' + y);
    }
    if (out.is_matrix()) {
        const T col{out.scalar, out.lanes};
        std::string parts;
        for (unsigned c = 0; c < out.columns; ++c) {
            parts += binary(op, col, col, col, extract(col, x, c), extract(col, y, c)) + ' ';
        }
        return value("OpCompositeConstruct", out, parts);
    }
    const bool fp = a.scalar == S::f32, signed_ = a.scalar == S::i32;
    if (fp && !options.fast_math && op >= B::equal && op <= B::greater_equal) return strict_float_compare(op, a, x, y);
    std::string instruction;
    switch (op) {
    case B::shift_left:
    case B::shift_right:
        y = value("OpBitwiseAnd", u32, y + ' ' + constant(31));
        instruction = op == B::shift_left ? "OpShiftLeftLogical" : "OpShiftRightLogical";
        break;
    case B::add:
        instruction = fp ? "OpFAdd" : "OpIAdd";
        break;
    case B::subtract:
        instruction = fp ? "OpFSub" : "OpISub";
        break;
    case B::multiply:
        instruction = fp ? "OpFMul" : "OpIMul";
        break;
    case B::divide:
        instruction = fp ? "OpFDiv" : signed_ ? "OpSDiv" : "OpUDiv";
        break;
    case B::modulo:
        if (signed_) {
            // Vulkan does not define negative OpSRem operands without maintenance8.
            // Truncating division retains the C++ remainder sign on every device.
            const auto quotient = value("OpSDiv", out, x + ' ' + y);
            return value("OpISub", out, x + ' ' + value("OpIMul", out, quotient + ' ' + y));
        }
        instruction = "OpUMod";
        break;
    case B::equal:
        instruction = fp ? "OpFOrdEqual" : a.is_bool() ? "OpLogicalEqual" : "OpIEqual";
        break;
    case B::not_equal:
        instruction = fp ? "OpFUnordNotEqual" : a.is_bool() ? "OpLogicalNotEqual" : "OpINotEqual";
        break;
    case B::less:
        instruction = fp ? "OpFOrdLessThan" : signed_ ? "OpSLessThan" : "OpULessThan";
        break;
    case B::less_equal:
        instruction = fp ? "OpFOrdLessThanEqual" : signed_ ? "OpSLessThanEqual" : "OpULessThanEqual";
        break;
    case B::greater:
        instruction = fp ? "OpFOrdGreaterThan" : signed_ ? "OpSGreaterThan" : "OpUGreaterThan";
        break;
    case B::greater_equal:
        instruction = fp ? "OpFOrdGreaterThanEqual" : signed_ ? "OpSGreaterThanEqual" : "OpUGreaterThanEqual";
        break;
    case B::bit_and:
        instruction = "OpBitwiseAnd";
        break;
    case B::bit_or:
        instruction = "OpBitwiseOr";
        break;
    case B::bit_xor:
        instruction = "OpBitwiseXor";
        break;
    case B::logical_and:
        instruction = "OpLogicalAnd";
        break;
    case B::logical_or:
        instruction = "OpLogicalOr";
        break;
    }
    return value(instruction, out, x + ' ' + y);
}

std::string SpirvGenerator::accurate_acos(T t, const std::string &x) {
    const auto fp = [&](float c) { return constant(std::bit_cast<std::uint32_t>(c), t); };
    const auto add = [&](const std::string &a, const std::string &b) { return value("OpFAdd", t, a + ' ' + b); };
    const auto sub = [&](const std::string &a, const std::string &b) { return value("OpFSub", t, a + ' ' + b); };
    const auto mul = [&](const std::string &a, const std::string &b) { return value("OpFMul", t, a + ' ' + b); };
    const T condition{S::bool_, t.lanes};
    const auto magnitude = value("OpExtInst", t, "%glsl FAbs " + x);
    const auto complement = value("OpFOrdGreaterThan", condition, magnitude + ' ' + fp(.5f));
    const auto root = value("OpExtInst", t, "%glsl Sqrt " + mul(fp(.5f), sub(fp(1.f), magnitude)));
    const auto reduced = value("OpSelect", t, complement + ' ' + root + ' ' + magnitude);
    const auto squared = mul(reduced, reduced);
    // asin Taylor coefficients through x^15. Range reduction confines
    // the polynomial argument to [0, 1/2], including both acos endpoints.
    constexpr std::array coefficients{1.f / 6.f,     3.f / 40.f,      5.f / 112.f,    35.f / 1152.f,
                                      63.f / 2816.f, 231.f / 13312.f, 143.f / 10240.f};
    auto polynomial = fp(coefficients.back());
    for (std::size_t i = coefficients.size() - 1; i > 0; --i)
        polynomial = add(mul(polynomial, squared), fp(coefficients[i - 1]));
    const auto asin = add(reduced, mul(mul(reduced, squared), polynomial));
    const auto positive =
        value("OpSelect", t, complement + ' ' + mul(fp(2.f), asin) + ' ' + sub(fp(1.57079632679489661923f), asin));
    const auto negative = strict_float_compare(runes::BinaryOp::less, t, x, fp(0.f));
    return value("OpSelect", t, negative + ' ' + sub(fp(3.14159265358979323846f), positive) + ' ' + positive);
}

std::string SpirvGenerator::expression(ir::NodeId id_) {
    return expression_cache.evaluate(id_, [&] { return emit_expression(id_); });
}

std::string SpirvGenerator::emit_expression(ir::NodeId id_) {
    const auto &n = f.node(id_);
    using N = ir::NodeKind;
    switch (n.kind) {
    case N::constant: {
        if (n.type.is_scalar()) return constant(n.immediate[0], n.type);
        std::string parts;
        for (unsigned k = 0; k < n.type.lanes; ++k) parts += constant(n.immediate[k], {n.type.scalar}) + ' ';
        return value("OpCompositeConstruct", n.type, parts);
    }
    case N::local:
        if (immutable_locals[id_]) return immutable_values[id_];
        return load(n.type, locals.at(id_));
    case N::subgroup_sum:
    case N::atomic_fetch_add:
        return load(n.type, locals.at(id_));
    case N::unary: {
        auto x = expression(n.operands[0]);
        if (n.unary == runes::UnaryOp::negate) {
            if (n.type.is_matrix())
                return binary(runes::BinaryOp::subtract, n.type, n.type, n.type, zero(type(n.type)), x);
            return value(n.type.scalar == S::f32 ? "OpFNegate" : "OpSNegate", n.type, x);
        }
        return value(n.unary == runes::UnaryOp::logical_not ? "OpLogicalNot" : "OpNot", n.type, x);
    }
    case N::binary: {
        auto x = expression(n.operands[0]), y = expression(n.operands[1]);
        return binary(n.binary, f.node(n.operands[0]).type, f.node(n.operands[1]).type, n.type, x, y);
    }
    case N::intrinsic: {
        const auto x = expression(n.operands[0]);
        if (n.intrinsic == runes::IntrinsicOp::isfinite) {
            const auto nan = value("OpIsNan", n.type, x);
            const auto inf = value("OpIsInf", n.type, x);
            return value("OpLogicalNot", n.type, value("OpLogicalOr", n.type, nan + ' ' + inf));
        }
        if (n.intrinsic == runes::IntrinsicOp::abs || n.intrinsic == runes::IntrinsicOp::ordered_min ||
            n.intrinsic == runes::IntrinsicOp::ordered_max) {
            T u = n.type, predicate = n.type;
            u.scalar = S::u32;
            predicate.scalar = S::bool_;
            const auto mask = constant(0x7fffffffu, u);
            const auto inf = constant(0x7f800000u, u), z = constant(0u, u);
            const auto a = value("OpBitcast", u, x);
            const auto am = value("OpBitwiseAnd", u, a + ' ' + mask);
            if (n.intrinsic == runes::IntrinsicOp::abs) return value("OpBitcast", n.type, am);
            const auto y = expression(n.operands[1]);
            const auto b = value("OpBitcast", u, y);
            const auto bm = value("OpBitwiseAnd", u, b + ' ' + mask);
            const auto constant_guard = [&] {
                const auto finite_or_inf = value("OpLogicalAnd", predicate,
                                                 value("OpULessThanEqual", predicate, am + ' ' + inf) + ' ' +
                                                     value("OpULessThanEqual", predicate, bm + ' ' + inf));
                return value("OpLogicalAnd", predicate,
                             finite_or_inf + ' ' +
                                 value("OpINotEqual", predicate, value("OpBitwiseOr", u, am + ' ' + bm) + ' ' + z));
            };
            bool native_compare = false, nonnegative_operand = false;
            for (const auto &[key, name] : matching_constants(n.type, x, y)) {
                if (key.first != n.type || (name != x && name != y)) continue;
                const auto magnitude = key.second & 0x7fffffffu;
                if (magnitude == 0u) {
                    // Strictly positive/negative, non-NaN floats each occupy
                    // one unsigned bit interval. Excluding both signed zeros
                    // retains the first operand on every zero tie. Select the
                    // original bits so subnormals do not depend on float mode.
                    const bool zero_left = name == x;
                    const bool positive = (n.intrinsic == runes::IntrinsicOp::ordered_max) == zero_left;
                    const auto offset = constant(positive ? 1u : 0x80000001u, u);
                    const auto shifted = value("OpISub", u, (zero_left ? b : a) + ' ' + offset);
                    const auto choose_b = value("OpULessThan", predicate, shifted + ' ' + inf);
                    return value("OpBitcast", n.type, value("OpSelect", u, choose_b + ' ' + b + ' ' + a));
                }
                // Flushing the other operand cannot change its relation to a
                // known normal value or infinity. Keep the integer NaN guard.
                native_compare |= magnitude >= 0x00800000u && magnitude <= 0x7f800000u;
                nonnegative_operand |= (key.second & 0x80000000u) == 0u;
            }
            if (native_compare) {
                const auto compare =
                    value(n.intrinsic == runes::IntrinsicOp::ordered_min ? "OpFOrdLessThan" : "OpFOrdGreaterThan",
                          predicate, y + ' ' + x);
                const auto selected = value("OpLogicalAnd", predicate, constant_guard() + ' ' + compare);
                return value("OpBitcast", n.type, value("OpSelect", u, selected + ' ' + b + ' ' + a));
            }
            // Signed bit ordering reverses for two negative values. Use a
            // single guarded predicate to select the original operand bits.
            uses_math = true;
            T signed_type = u;
            signed_type.scalar = S::i32;
            const auto ai = value("OpBitcast", signed_type, a), bi = value("OpBitcast", signed_type, b);
            if (nonnegative_operand) {
                const auto selected = value(
                    "OpBitcast", u,
                    value("OpExtInst", signed_type,
                          std::string{"%glsl "} + (n.intrinsic == runes::IntrinsicOp::ordered_min ? "SMin " : "SMax ") +
                              ai + ' ' + bi));
                return value("OpBitcast", n.type, value("OpSelect", u, constant_guard() + ' ' + selected + ' ' + a));
            }
            const auto nan =
                value("OpLogicalOr", predicate, value("OpIsNan", predicate, x) + ' ' + value("OpIsNan", predicate, y));
            const auto nonzero =
                value("OpINotEqual", predicate,
                      value("OpBitwiseAnd", u, value("OpBitwiseOr", u, a + ' ' + b) + ' ' + mask) + ' ' + z);
            const auto ordered =
                value("OpLogicalAnd", predicate, value("OpLogicalNot", predicate, nan) + ' ' + nonzero);
            const auto negative =
                value("OpSLessThan", predicate,
                      value("OpBitwiseAnd", signed_type, ai + ' ' + bi) + ' ' + constant(0u, signed_type));
            const auto compare =
                value(n.intrinsic == runes::IntrinsicOp::ordered_min ? "OpSLessThan" : "OpSGreaterThan", predicate,
                      bi + ' ' + ai);
            const auto choose_b =
                value("OpLogicalAnd", predicate,
                      ordered + ' ' + value("OpLogicalNotEqual", predicate, compare + ' ' + negative));
            return value("OpBitcast", n.type, value("OpSelect", u, choose_b + ' ' + b + ' ' + a));
        }
        uses_math = true;
        if (n.intrinsic == runes::IntrinsicOp::acos && !options.fast_math) return accurate_acos(n.type, x);
        constexpr std::array names{"Sqrt", "Sin", "Cos", "Floor", "Atan2", "Acos",
                                   "Exp",  "",    "Pow", "Exp2",  "Log2",  "Fma"};
        std::string operands = "%glsl " + std::string{names[static_cast<unsigned>(n.intrinsic)]} + ' ' + x;
        for (unsigned i = 1; i < runes::intrinsic_arity(n.intrinsic); ++i) {
            operands += ' ' + expression(n.operands[i]);
        }
        auto result = value("OpExtInst", n.type, operands);
        if (!options.fast_math && (n.intrinsic == runes::IntrinsicOp::exp || n.intrinsic == runes::IntrinsicOp::exp2)) {
            // Float-controls preservation applies to core arithmetic, not
            // GLSL extended instructions. Observe exceptional input bits so
            // exp(0 * overflow) cannot turn into exp(0) after specialization.
            T bits_type = n.type, predicate = n.type;
            bits_type.scalar = S::u32;
            predicate.scalar = S::bool_;
            const auto bits = value("OpBitcast", bits_type, x);
            const auto magnitude = value("OpBitwiseAnd", bits_type, bits + ' ' + constant(0x7fffffffu, bits_type));
            const auto infinity = constant(0x7f800000u, bits_type);
            const auto nan = value("OpUGreaterThan", predicate, magnitude + ' ' + infinity);
            const auto exceptional = value("OpUGreaterThanEqual", predicate, magnitude + ' ' + infinity);
            const auto negative =
                value("OpUGreaterThanEqual", predicate, bits + ' ' + constant(0x80000000u, bits_type));
            const auto infinite_result =
                value("OpSelect", bits_type, negative + ' ' + constant(0u, bits_type) + ' ' + infinity);
            const auto quiet_nan = value("OpBitwiseOr", bits_type, bits + ' ' + constant(0x00400000u, bits_type));
            const auto special_result = value("OpSelect", bits_type, nan + ' ' + quiet_nan + ' ' + infinite_result);
            result = value("OpSelect", n.type,
                           exceptional + ' ' + value("OpBitcast", n.type, special_result) + ' ' + result);
        }
        // Explicit FMA keeps its single-operation semantics even with fast math.
        if (n.intrinsic == runes::IntrinsicOp::fma) annotations << "OpDecorate " << result << " NoContraction\n";
        return result;
    }
    case N::trace_closest:
    case N::trace_occluded:
        return load(boolean, locals[n.id]);
    case N::trace_result:
        return load(n.type, ray_results.at(n.operands[0]).at(n.index));
    case N::bitcast:
        return value("OpBitcast", n.type, expression(n.operands[0]));
    case N::cast:
        return cast(f.node(n.operands[0]).type, n.type, expression(n.operands[0]));
    case N::construct: {
        std::string parts;
        for (unsigned k = 0; k < n.immediate[0]; ++k) parts += expression(n.operands[k]) + ' ';
        if (n.immediate[0] == 1 && n.type.is_vector() && f.node(n.operands[0]).type.is_scalar()) {
            auto one = parts;
            for (unsigned k = 1; k < n.type.lanes; ++k) parts += one;
        }
        return value("OpCompositeConstruct", n.type, parts);
    }
    case N::extract:
        return extract(n.type, expression(n.operands[0]), n.index);
    case N::subgroup_size:
        return load(u32, subgroup_size_id);
    case N::subgroup_lane_id:
        return load(u32, subgroup_lane_id);
    case N::dispatch_id:
        return extract(u32, load({S::u32, 3}, global_id), n.index);
    case N::thread_id:
        return extract(u32, load({S::u32, 3}, local_id), n.index);
    case N::threadgroup_id:
        return extract(u32, load({S::u32, 3}, group_id), n.index);
    case N::threadgroup_size:
        return "%local" + std::to_string(n.index);
    case N::dispatch_size:
        return word("%metadata", constant(n.index));
    case N::aggregate_extract:
    case N::aggregate_insert:
        throw std::runtime_error{"aggregate operation was not legalized"};
    case N::buffer_size:
        return word("%metadata", constant(4 + n.index));
    case N::buffer_read: {
        if (float_atomic_buffers.at(n.index))
            return load(f32, float_pointer(args.at(n.index), expression(n.operands[0])));
        auto offset = value("OpIMul", u32,
                            expression(n.operands[0]) + ' ' +
                                constant(static_cast<std::uint32_t>(f.parameters[n.index].element_type.size_bytes())));
        return storage_read(n.type, args.at(n.index), add(offset, n.immediate[0]), false, n.immediate[2] != 0);
    }
    case N::uniform_read:
        if (f.parameters[n.index].kind == ParameterKind::value) {
            const auto base = artifact.uses_push_constants ? 0u : 4u + static_cast<std::uint32_t>(f.parameters.size());
            const auto offset = (base + artifact.parameters[n.index].binding) * 4u + n.immediate[0];
            return storage_read(n.type, args[n.index], constant(offset), false, true, artifact.uses_push_constants);
        }
        return storage_read(n.type, args.at(n.index), constant(n.immediate[0]), false, n.immediate[2] != 0);
    case N::private_read:
    case N::shared_read:
        return load(n.type, array_pointer(n.kind == N::shared_read, n.index, expression(n.operands[0])));
    case N::texture_read:
        return value("OpImageRead", n.type,
                     result("OpLoad", image_types[n.index], args[n.index]) + ' ' + expression(n.operands[0]));
    case N::texture_size: {
        auto img = result("OpLoad", image_types[n.index], args[n.index]);
        auto sampled = artifact.parameters[n.index].kind == SpirvResourceKind::sampled_image;
        auto size = value(sampled ? "OpImageQuerySizeLod" : "OpImageQuerySize", {S::u32, 2},
                          img + (sampled ? ' ' + constant(0) : ""));
        return extract(u32, size, n.immediate[0]);
    }
    case N::texture_sample_level: {
        auto source = args[n.index];
        const bool table = f.parameters[n.index].texture_count != 0;
        if (table) {
            // Decorate the descriptor access and the final sampled image, not just
            // the source index, which can be a shared constant or another expression.
            source = result("OpAccessChain", pointer("%texture_sampled", "UniformConstant"),
                            source + ' ' + expression(n.operands[2]));
            annotations << "OpDecorate " << source << " NonUniform\n";
        }
        auto img = result("OpLoad", image_types[n.index], source);
        auto sampler = result("OpLoad", "%sampler_type", args.at(n.immediate[0]));
        auto sampled = result("OpSampledImage", "%sampled_image", img + ' ' + sampler);
        if (table) annotations << "OpDecorate " << img << " NonUniform\nOpDecorate " << sampled << " NonUniform\n";
        return value("OpImageSampleExplicitLod", n.type,
                     sampled + ' ' + expression(n.operands[0]) + " Lod " + expression(n.operands[1]));
    }
    case N::vertex_id:
        return value("OpBitcast", u32, load(i32, vertex_id));
    case N::instance_id:
        return value("OpBitcast", u32, load(i32, instance_id));
    case N::stage_input:
        if (f.entry == runes::EntryKind::vertex) {
            auto it = std::find_if(options.attributes.begin(), options.attributes.end(),
                                   [&](auto &a) { return a.location == n.index; });
            const auto size = n.type.storage_scalar_count() * (n.type.is_bool() ? 1u : 4u);
            if (it == options.attributes.end() || it->type != n.type || it->offset > options.vertex_stride ||
                size > options.vertex_stride - it->offset)
                throw std::runtime_error{"invalid SPIR-V vertex attribute layout"};
            auto offset = value("OpIMul", u32,
                                value("OpBitcast", u32, load(i32, vertex_id)) + ' ' +
                                    constant(static_cast<std::uint32_t>(options.vertex_stride)));
            return storage_read(n.type, "%vertices", add(offset, static_cast<std::uint32_t>(it->offset)),
                                options.vertex_stride % 4 || it->offset % 4);
        }
        return cast(io_type(n.type), n.type, load(io_type(n.type), varyings.at(n.index)));
    }
    throw std::runtime_error{"unhandled SPIR-V expression"};
}

} // namespace runes::codegen::detail
