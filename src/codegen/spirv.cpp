#include <runes/codegen/spirv.hpp>
#include <bit>
#include "../ir/evaluation_cache.hpp"
#include "../ir/uniformity.hpp"
#include "tile_matmul.hpp"
#include <spirv-tools/libspirv.hpp>

#include <algorithm>
#include <functional>
#include <iomanip>
#include <map>
#include <sstream>
#include <stdexcept>

namespace runes::codegen {
namespace {
using T = ir::Type;
using S = ir::ScalarKind;
constexpr T u32{S::u32}, i32{S::i32}, f32{S::f32}, boolean{S::bool_};

// Emit SPIR-V instructions, not an intermediate shading language. SPIRV-Tools
// resolves symbolic IDs and checks the complete Vulkan module before handoff.
class Generator {
    const ir::Function &f;
    const SpirvOptions &options;
    SpirvArtifact artifact;
    std::ostringstream declarations, annotations, body;
    std::map<T, std::string> types;
    std::map<std::string, std::string> pointers, nulls, arrays;
    std::map<std::pair<T, std::uint32_t>, std::string> constants;
    std::vector<std::string> interfaces, args, image_types, locals, private_arrays, shared_arrays;
    std::map<ir::NodeId, std::string> ray_queries;
    std::map<ir::NodeId, std::array<std::string, 4>> ray_results;
    std::map<std::uint32_t, std::string> varyings;
    std::vector<std::pair<std::string, std::string>> loops;
    std::string global_id, local_id, group_id, vertex_id, instance_id, position, color, active;
    std::string subgroup_size_id, subgroup_lane_id;
    std::uint32_t next{0};
    bool terminated{false};
    bool uses_math{false};
    bool uses_ray_query{false};
    ir::detail::EvaluationCache<std::string> expression_cache;
    std::vector<bool> immutable_locals;
    std::vector<std::string> immutable_values;
    std::vector<bool> float_atomic_buffers;
    detail::TileMatrixStorage matrices;
    std::string current_block, half_type, matrix_a_type, matrix_b_type, matrix_c_type, matrix_zero;
    std::string matrix_a, matrix_b, matrix_output, subgroup_id;

    void classify_locals() {
        const auto count = f.nodes.size();
        immutable_locals.resize(count);
        immutable_values.resize(count);
        float_atomic_buffers.resize(f.parameters.size());
        std::vector<bool> written(count), initialized(count);
        for (const auto &b : f.blocks) for (const auto &s : b.statements) {
            if (s.kind == ir::StatementKind::declare_local) {
                initialized[s.operands[0]] = s.operands[1] != ir::invalid_node;
            } else if (s.kind == ir::StatementKind::assign_local || s.kind == ir::StatementKind::for_) {
                // for_ writes its induction local without assign_local statements.
                written[s.operands[0]] = true;
            }
        }
        auto &metrics = artifact.local_storage;
        metrics.supported = true;
        metrics.enabled = options.immutable_locals;
        // Compute entries are split into separate selection(active) regions at
        // top-level barriers. Lexical IR scope alone does not prove dominance
        // between these generated regions; retain storage for the whole entry.
        metrics.control_flow_fallback = f.entry == ir::EntryKind::compute &&
            std::any_of(f.block(f.entry_block).statements.begin(), f.block(f.entry_block).statements.end(),
                        [](const auto &s) { return s.kind == ir::StatementKind::barrier; });

        // Atomic and trace nodes retain their own result storage. A local
        // snapshot reads that storage at its declaration, just like any other
        // initializer; its dependencies do not affect write-once eligibility.
        for (const auto &n : f.nodes) {
            if (n.kind == ir::NodeKind::atomic_fetch_add && n.type == f32) {
                float_atomic_buffers.at(n.index) = true;
                artifact.uses_float_atomic_add = true;
            }
            if (n.kind != ir::NodeKind::local) continue;
            if (written[n.id]) ++metrics.mutable_locals;
            const bool eligible = initialized[n.id] && !written[n.id];
            if (eligible) ++metrics.eligible;
            immutable_locals[n.id] = eligible && metrics.enabled && !metrics.control_flow_fallback;
            if (immutable_locals[n.id]) ++metrics.lowered;
            else ++metrics.retained;
        }
    }

    std::string id() { return "%r" + std::to_string(++next); }
    std::string type(T t) {
        if (auto it = types.find(t); it != types.end())
            return it->second;
        const auto name = id();
        if (t.is_matrix()) {
            const auto column = type({t.scalar, t.lanes, 1});
            declarations << name << " = OpTypeMatrix " << column << ' ' << unsigned(t.columns) << '\n';
        } else if (t.is_vector()) {
            const auto scalar = type({t.scalar});
            declarations << name << " = OpTypeVector " << scalar << ' ' << unsigned(t.lanes) << '\n';
        } else {
            const char *op = t.scalar == S::void_   ? "OpTypeVoid"
                             : t.scalar == S::bool_ ? "OpTypeBool"
                             : t.scalar == S::f32   ? "OpTypeFloat 32"
                             : t.scalar == S::u32   ? "OpTypeInt 32 0"
                                                    : "OpTypeInt 32 1";
            declarations << name << " = " << op << '\n';
        }
        return types[t] = name;
    }
    std::string pointer(const std::string &t, const std::string &storage) {
        const auto key = storage + t;
        if (auto it = pointers.find(key); it != pointers.end())
            return it->second;
        auto p = id();
        declarations << p << " = OpTypePointer " << storage << ' ' << t << '\n';
        return pointers[key] = p;
    }
    std::string zero(const std::string &t) {
        if (auto it = nulls.find(t); it != nulls.end())
            return it->second;
        auto z = id();
        declarations << z << " = OpConstantNull " << t << '\n';
        return nulls[t] = z;
    }
    std::string constant(std::uint32_t word, T t = u32) {
        const auto key = std::pair{t, word};
        if (auto it = constants.find(key); it != constants.end())
            return it->second;
        auto n = id();
        const auto tid = type(t);
        if (t.is_vector()) {
            const auto scalar = constant(word, {t.scalar});
            declarations << n << " = OpConstantComposite " << tid;
            for (unsigned k = 0; k < t.lanes; ++k)
                declarations << ' ' << scalar;
        } else if (t.is_bool()) {
            declarations << n << " = " << (word ? "OpConstantTrue " : "OpConstantFalse ") << tid;
        } else if (t.scalar == S::f32) {
            const auto exponent = (word >> 23) & 255u;
            std::ostringstream literal;
            if (word >> 31)
                literal << '-';
            literal << (exponent ? "0x1." : "0x0.") << std::hex << std::setw(6) << std::setfill('0')
                    << ((word & 0x7fffffu) << 1) << 'p' << std::dec
                    << (exponent ? static_cast<int>(exponent) - 127 : -126);
            declarations << n << " = OpConstant " << tid << ' ' << literal.str();
        } else {
            declarations << n << " = OpConstant " << tid << ' ';
            if (t.scalar == S::i32)
                declarations << static_cast<std::int32_t>(word);
            else
                declarations << word;
        }
        declarations << '\n';
        return constants[key] = n;
    }
    std::string result(const std::string &op, const std::string &tid, const std::string &operands = {}) {
        auto n = id();
        body << n << " = " << op << ' ' << tid << ' ' << operands << '\n';
        return n;
    }
    std::string value(const std::string &op, T t, const std::string &operands) {
        auto n = result(op, type(t), operands);
        if (!options.fast_math && t.scalar == S::f32 &&
            (op == "OpFAdd" || op == "OpFSub" || op == "OpFMul" || op.starts_with("OpMatrixTimes")))
            annotations << "OpDecorate " << n << " NoContraction\n";
        return n;
    }
    std::string extract(T t, const std::string &v, unsigned component) {
        return value("OpCompositeExtract", t, v + ' ' + std::to_string(component));
    }
    std::string load(T t, const std::string &p) { return value("OpLoad", t, p); }
    void store(const std::string &p, const std::string &v) { body << "OpStore " << p << ' ' << v << '\n'; }
    void label(const std::string &l) {
        body << l << " = OpLabel\n";
        current_block = l;
        terminated = false;
    }
    void branch(const std::string &l) {
        if (!terminated)
            body << "OpBranch " << l << '\n';
        terminated = true;
    }
    std::string global(const std::string &tid, const std::string &storage, const std::string &name = {}) {
        auto n = name.empty() ? id() : name;
        auto p = pointer(tid, storage);
        declarations << n << " = OpVariable " << p << ' ' << storage << '\n';
        interfaces.push_back(n);
        return n;
    }
    std::string builtin(T t, const char *semantic) {
        auto n = global(type(t), "Input");
        annotations << "OpDecorate " << n << " BuiltIn " << semantic << '\n';
        return n;
    }
    std::string cast(T from, T to, const std::string &v) {
        if (from == to)
            return v;
        if (to.is_bool())
            return value(from.scalar == S::f32 ? "OpFUnordNotEqual" : "OpINotEqual", to,
                         v + ' ' + zero(type(from)));
        if (from.is_bool())
            return value("OpSelect", to,
                         v + ' ' + constant(to.scalar == S::f32 ? 0x3f800000u : 1u, to) + ' ' +
                             zero(type(to)));
        const char *op = "OpBitcast";
        if (from.scalar == S::f32)
            op = to.scalar == S::i32 ? "OpConvertFToS" : "OpConvertFToU";
        else if (to.scalar == S::f32)
            op = from.scalar == S::i32 ? "OpConvertSToF" : "OpConvertUToF";
        return value(op, to, v);
    }
    std::string word_pointer(const std::string &buffer, const std::string &index) {
        return result("OpAccessChain", pointer(type(u32), "StorageBuffer"),
                      buffer + ' ' + constant(0) + ' ' + index);
    }
    std::string float_pointer(const std::string &buffer, const std::string &index) {
        return result("OpAccessChain", pointer(type(f32), "StorageBuffer"),
                      buffer + ' ' + constant(0) + ' ' + index);
    }
    std::string word(const std::string &buffer, const std::string &index) {
        return load(u32, word_pointer(buffer, index));
    }
    std::string add(const std::string &a, std::uint32_t b) {
        return b ? value("OpIAdd", u32, a + ' ' + constant(b)) : a;
    }
    std::string storage_read(T t, const std::string &buffer, const std::string &byte_offset,
                             bool unaligned = false) {
        std::vector<std::string> components;
        for (unsigned c = 0; c < t.columns; ++c) {
            std::string column;
            for (unsigned l = 0; l < t.lanes; ++l) {
                const auto offset = add(byte_offset, (c * t.column_stride() + l) * (t.is_bool() ? 1u : 4u));
                auto index = value("OpShiftRightLogical", u32, offset + ' ' + constant(2));
                auto v = word(buffer, index);
                if (unaligned && !t.is_bool()) {
                    auto shift =
                        value("OpIMul", u32,
                              value("OpBitwiseAnd", u32, offset + ' ' + constant(3)) + ' ' + constant(8));
                    auto needs_high = value("OpINotEqual", boolean, shift + ' ' + constant(0));
                    auto yes = id(), no = id(), merge = id();
                    body << "OpSelectionMerge " << merge << " None\nOpBranchConditional " << needs_high << ' '
                         << yes << ' ' << no << '\n';
                    label(yes);
                    auto low = value("OpShiftRightLogical", u32, v + ' ' + shift);
                    auto high_shift = value("OpISub", u32, constant(32) + ' ' + shift);
                    auto high =
                        value("OpShiftLeftLogical", u32, word(buffer, add(index, 1)) + ' ' + high_shift);
                    auto combined = value("OpBitwiseOr", u32, low + ' ' + high);
                    branch(merge);
                    label(no);
                    branch(merge);
                    label(merge);
                    v = value("OpPhi", u32, combined + ' ' + yes + ' ' + v + ' ' + no);
                }
                if (t.is_bool()) {
                    auto shift =
                        value("OpIMul", u32,
                              value("OpBitwiseAnd", u32, offset + ' ' + constant(3)) + ' ' + constant(8));
                    v = value("OpShiftRightLogical", u32, v + ' ' + shift);
                    v = value("OpBitwiseAnd", u32, v + ' ' + constant(255));
                    v = cast(u32, boolean, v);
                } else if (t.scalar != S::u32)
                    v = value("OpBitcast", {t.scalar}, v);
                if (!column.empty())
                    column += ' ';
                column += v;
            }
            components.push_back(t.lanes == 1 ? column
                                              : value("OpCompositeConstruct", {t.scalar, t.lanes}, column));
        }
        if (t.columns == 1)
            return components[0];
        std::string all;
        for (auto &v : components)
            all += v + ' ';
        return value("OpCompositeConstruct", t, all);
    }
    void storage_write(T t, const std::string &buffer, const std::string &index, const std::string &v) {
        for (unsigned c = 0; c < t.columns; ++c) {
            auto col = t.is_matrix() ? extract({t.scalar, t.lanes}, v, c) : v;
            for (unsigned l = 0; l < t.lanes; ++l) {
                auto scalar = t.lanes == 1 ? col : extract({t.scalar}, col, l);
                if (t.scalar != S::u32)
                    scalar = value("OpBitcast", u32, scalar);
                store(word_pointer(buffer, add(index, c * t.column_stride() + l)), scalar);
            }
        }
    }
    std::string array_type(const std::string &tid, std::uint32_t count) {
        auto key = tid + ':' + std::to_string(count);
        if (auto it = arrays.find(key); it != arrays.end())
            return it->second;
        auto n = id();
        auto size = constant(count);
        declarations << n << " = OpTypeArray " << tid << ' ' << size << '\n';
        return arrays[key] = n;
    }
    std::string array_type(T t, std::uint32_t count) { return array_type(type(t), count); }
    std::string array_pointer(bool shared, unsigned index, const std::string &element) {
        auto t = (shared ? f.shared_allocations : f.private_allocations).at(index).element_type;
        return result("OpAccessChain", pointer(type(t), shared ? "Workgroup" : "Function"),
                      (shared ? shared_arrays : private_arrays).at(index) + ' ' + element);
    }
    std::string binary(ir::BinaryOp op, T a, T b, T out, std::string x, std::string y) {
        using B = ir::BinaryOp;
        if (op == B::multiply && (a.is_matrix() || b.is_matrix())) {
            if (a.is_matrix() && b.is_matrix())
                return value("OpMatrixTimesMatrix", out, x + ' ' + y);
            if (a.is_matrix() && b.is_vector())
                return value("OpMatrixTimesVector", out, x + ' ' + y);
            if (a.is_vector() && b.is_matrix())
                return value("OpVectorTimesMatrix", out, x + ' ' + y);
            if (!a.is_matrix())
                std::swap(x, y);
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
            instruction = signed_ ? "OpSRem" : "OpUMod";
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
            instruction = fp        ? "OpFOrdGreaterThanEqual"
                          : signed_ ? "OpSGreaterThanEqual"
                                    : "OpUGreaterThanEqual";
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
    const SpirvVarying &varying(unsigned index) const {
        const auto it = std::find_if(options.varyings.begin(), options.varyings.end(),
                                     [&](const auto &v) { return v.logical_location == index; });
        if (it == options.varyings.end())
            throw std::runtime_error{"missing SPIR-V stage varying"};
        return *it;
    }
    static T io_type(T t) {
        if (t.is_bool())
            t.scalar = S::u32;
        return t;
    }
    std::string accurate_acos(T t, const std::string &x) {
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
        constexpr std::array coefficients{1.f / 6.f, 3.f / 40.f, 5.f / 112.f,
            35.f / 1152.f, 63.f / 2816.f, 231.f / 13312.f, 143.f / 10240.f};
        auto polynomial = fp(coefficients.back());
        for (std::size_t i = coefficients.size() - 1; i > 0; --i)
            polynomial = add(mul(polynomial, squared), fp(coefficients[i - 1]));
        const auto asin = add(reduced, mul(mul(reduced, squared), polynomial));
        const auto positive = value("OpSelect", t, complement + ' ' + mul(fp(2.f), asin) + ' ' +
            sub(fp(1.57079632679489661923f), asin));
        const auto negative = value("OpFOrdLessThan", condition, x + ' ' + fp(0.f));
        return value("OpSelect", t, negative + ' ' + sub(fp(3.14159265358979323846f), positive) + ' ' + positive);
    }
    std::string expression(ir::NodeId id_) {
        return expression_cache.evaluate(id_, [&] { return emit_expression(id_); });
    }
    std::string emit_expression(ir::NodeId id_) {
        const auto &n = f.node(id_);
        using N = ir::NodeKind;
        switch (n.kind) {
        case N::constant: {
            if (n.type.is_scalar())
                return constant(n.immediate[0], n.type);
            std::string parts;
            for (unsigned k = 0; k < n.type.lanes; ++k)
                parts += constant(n.immediate[k], {n.type.scalar}) + ' ';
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
            if (n.unary == ir::UnaryOp::negate) {
                if (n.type.is_matrix())
                    return binary(ir::BinaryOp::subtract, n.type, n.type, n.type, zero(type(n.type)), x);
                return value(n.type.scalar == S::f32 ? "OpFNegate" : "OpSNegate", n.type, x);
            }
            return value(n.unary == ir::UnaryOp::logical_not ? "OpLogicalNot" : "OpNot", n.type, x);
        }
        case N::binary: {
            auto x = expression(n.operands[0]), y = expression(n.operands[1]);
            return binary(n.binary, f.node(n.operands[0]).type, f.node(n.operands[1]).type, n.type, x, y);
        }
        case N::intrinsic: {
            const auto x = expression(n.operands[0]);
            if (n.intrinsic == ir::IntrinsicOp::isfinite) {
                const auto nan = value("OpIsNan", n.type, x);
                const auto inf = value("OpIsInf", n.type, x);
                return value("OpLogicalNot", n.type, value("OpLogicalOr", n.type, nan + ' ' + inf));
            }
            uses_math = true;
            if (n.intrinsic == ir::IntrinsicOp::acos && !options.fast_math)
                return accurate_acos(n.type, x);
            constexpr std::array names{"Sqrt", "Sin", "Cos", "Floor", "Atan2", "Acos", "Exp", "", "Pow", "Exp2", "Log2", "Fma"};
            std::string operands = "%glsl " + std::string{names[static_cast<unsigned>(n.intrinsic)]} + ' ' + x;
            for (unsigned i = 1; i < ir::intrinsic_arity(n.intrinsic); ++i) {
                operands += ' ' + expression(n.operands[i]);
            }
            auto result = value("OpExtInst", n.type, operands);
            // Explicit FMA keeps its single-operation semantics even with fast math.
            if (n.intrinsic == ir::IntrinsicOp::fma)
                annotations << "OpDecorate " << result << " NoContraction\n";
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
            for (unsigned k = 0; k < n.immediate[0]; ++k)
                parts += expression(n.operands[k]) + ' ';
            if (n.immediate[0] == 1 && n.type.is_vector() && f.node(n.operands[0]).type.is_scalar()) {
                auto one = parts;
                for (unsigned k = 1; k < n.type.lanes; ++k)
                    parts += one;
            }
            return value("OpCompositeConstruct", n.type, parts);
        }
        case N::extract:
            return extract(n.type, expression(n.operands[0]), n.index);
        case N::subgroup_size: return load(u32, subgroup_size_id);
        case N::subgroup_lane_id: return load(u32, subgroup_lane_id);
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
        case N::buffer_size:
            return word("%metadata", constant(4 + n.index));
        case N::buffer_read: {
            if (float_atomic_buffers.at(n.index))
                return load(f32, float_pointer(args.at(n.index), expression(n.operands[0])));
            auto offset = value("OpIMul", u32,
                                expression(n.operands[0]) + ' ' +
                                    constant(static_cast<std::uint32_t>(n.type.size_bytes())));
            return storage_read(n.type, args.at(n.index), offset);
        }
        case N::uniform_read:
            return storage_read(n.type, args.at(n.index), constant(0));
        case N::private_read:
        case N::shared_read:
            return load(n.type, array_pointer(n.kind == N::shared_read, n.index, expression(n.operands[0])));
        case N::texture_read:
            return value("OpImageRead", n.type,
                         result("OpLoad", image_types[n.index], args[n.index]) + ' ' +
                             expression(n.operands[0]));
        case N::texture_size: {
            auto img = result("OpLoad", image_types[n.index], args[n.index]);
            auto sampled = artifact.parameters[n.index].kind == SpirvResourceKind::sampled_image;
            auto size = value(sampled ? "OpImageQuerySizeLod" : "OpImageQuerySize", {S::u32, 2},
                              img + (sampled ? ' ' + constant(0) : ""));
            return extract(u32, size, n.immediate[0]);
        }
        case N::texture_sample_level: {
            auto img = result("OpLoad", image_types[n.index], args[n.index]);
            auto sampler = result("OpLoad", "%sampler_type", args.at(n.immediate[0]));
            auto sampled = result("OpSampledImage", "%sampled_image", img + ' ' + sampler);
            return value("OpImageSampleExplicitLod", n.type,
                         sampled + ' ' + expression(n.operands[0]) + " Lod " + expression(n.operands[1]));
        }
        case N::vertex_id:
            return value("OpBitcast", u32, load(i32, vertex_id));
        case N::instance_id:
            return value("OpBitcast", u32, load(i32, instance_id));
        case N::stage_input:
            if (f.entry == ir::EntryKind::vertex) {
                auto it = std::find_if(options.attributes.begin(), options.attributes.end(),
                                       [&](auto &a) { return a.location == n.index; });
                const auto size = n.type.storage_scalar_count() * (n.type.is_bool() ? 1u : 4u);
                if (it == options.attributes.end() || it->type != n.type ||
                    it->offset > options.vertex_stride || size > options.vertex_stride - it->offset)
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
    static constexpr std::size_t selection_budget = 16;
    bool speculatable(ir::NodeId node, std::size_t &cost) const {
        std::vector<ir::NodeId> pending{node};
        while (!pending.empty()) {
            const auto id = pending.back();
            pending.pop_back();
            const auto &n = f.node(id);
            using K = ir::NodeKind;
            if (n.kind == K::constant || n.kind == K::local) continue;
            if (++cost > selection_budget) return false;
            switch (n.kind) {
            case K::unary:
                if (n.type.scalar == S::f32) return false;
                break;
            case K::binary:
                if (f.node(n.operands[0]).type.scalar == S::f32 ||
                    n.binary == ir::BinaryOp::divide || n.binary == ir::BinaryOp::modulo)
                    return false;
                break;
            case K::cast:
                if (f.node(n.operands[0]).type.scalar == S::f32) return false;
                break;
            case K::construct:
            case K::extract:
            case K::bitcast:
                break;
            default:
                return false;
            }
            for (auto operand : n.operands)
                if (operand != ir::invalid_node) pending.push_back(operand);
        }
        return true;
    }
    const ir::Statement *selection_assignment(ir::BlockId block) const {
        const auto &statements = f.block(block).statements;
        // Bound speculation by counting snapshot
        // declarations and value operations per arm.
        if (statements.empty() || statements.size() > selection_budget) return nullptr;
        auto cost = statements.size();
        const auto &assignment = statements.back();
        if (assignment.kind != ir::StatementKind::assign_local ||
            f.node(assignment.operands[0]).type.is_matrix() || !speculatable(assignment.operands[1], cost))
            return nullptr;
        for (std::size_t i = 0; i + 1 < statements.size(); ++i) {
            const auto &s = statements[i];
            if (s.kind != ir::StatementKind::declare_local || !immutable_locals[s.operands[0]] ||
                !speculatable(s.operands[1], cost))
                return nullptr;
        }
        return &assignment;
    }
    bool select_assignment(const ir::Statement &s, const std::string &condition) {
        const auto *yes = selection_assignment(s.body);
        if (!yes) return false;
        const bool has_else = s.else_body != ir::invalid_block && !f.block(s.else_body).statements.empty();
        const auto *no = has_else ? selection_assignment(s.else_body) : nullptr;
        if (has_else && (!no || no->operands[0] != yes->operands[0])) return false;

        // Only branch-local snapshots and one local assignment move here.
        // Resource reads/effects, integer division and FP arithmetic retain
        // their control flow; both alternatives see the same incoming locals.
        auto incoming = [&](ir::BlockId block, const ir::Statement &assignment) {
            const auto &statements = f.block(block).statements;
            for (std::size_t i = 0; i + 1 < statements.size(); ++i) statement(statements[i]);
            return expression(assignment.operands[1]);
        };
        const auto y = incoming(s.body, *yes);
        const auto n = no ? incoming(s.else_body, *no) : expression(yes->operands[0]);
        const auto target = yes->operands[0];
        store(locals[target], value("OpSelect", f.node(target).type, condition + ' ' + y + ' ' + n));
        return true;
    }
    void selection(const std::string &condition, const std::function<void()> &yes,
                   const std::function<void()> &no = {}) {
        auto a = id(), merge = id();
        const auto b = no ? id() : merge;
        body << "OpSelectionMerge " << merge << " None\nOpBranchConditional " << condition << ' ' << a << ' '
             << b << '\n';
        label(a);
        yes();
        branch(merge);
        if (no) {
            label(b);
            no();
            branch(merge);
        }
        label(merge);
    }
    void block(ir::BlockId b) {
        for (auto &s : f.block(b).statements) {
            if (terminated)
                break;
            statement(s);
        }
    }
    // The generated loops use SSA induction values, so native matrix lowering
    // adds no function variables or changes to the scalar/vector type system.
    void indexed_loop(const std::string &start, std::uint32_t end, std::uint32_t step,
                      const std::function<void(const std::string &)> &emit) {
        const auto entry = current_block;
        const auto header = id(), begin = id(), cont = id(), merge = id(), index = id(), next_index = id();
        branch(header); label(header);
        const auto uint_type = type(u32);
        body << index << " = OpPhi " << uint_type << ' ' << start << ' ' << entry << ' '
             << next_index << ' ' << cont << '\n';
        const auto condition = value("OpULessThan", boolean, index + ' ' + constant(end));
        body << "OpLoopMerge " << merge << ' ' << cont << " None\nOpBranchConditional "
             << condition << ' ' << begin << ' ' << merge << '\n';
        label(begin); emit(index); branch(cont); label(cont);
        body << next_index << " = OpIAdd " << uint_type << ' ' << index << ' ' << constant(step) << '\n';
        branch(header); label(merge);
    }
    std::string matrix_pointer(const std::string &array, const std::string &element, bool half) {
        return result("OpAccessChain", pointer(half ? half_type : type(f32), "Workgroup"), array + ' ' + element);
    }
    void matrix_barrier() {
        body << "OpControlBarrier " << constant(2) << ' ' << constant(2) << ' ' << constant(0x108) << '\n';
    }
    void tile_dot(const ir::Statement &statement) {
        const auto &layout = matrices.layouts.at(statement.index);
        if (!layout) { block(statement.body); return; }
        const auto &dot = f.tile_dots[statement.index];
        const auto &mode = *options.native_tile_matmul;
        const auto lane = extract(u32, load({S::u32, 3}, local_id), 0);
        const auto fill = [&](const std::string &scratch, unsigned shared, std::uint32_t rows,
                              std::uint32_t cols, std::uint32_t padded_rows, std::uint32_t padded_cols) {
            indexed_loop(lane, padded_rows*padded_cols, dot.group_size, [&](const auto &index) {
                const auto row = value("OpUDiv", u32, index + ' ' + constant(padded_cols));
                const auto col = value("OpUMod", u32, index + ' ' + constant(padded_cols));
                const auto valid_row = value("OpULessThan", boolean, row + ' ' + constant(rows));
                const auto valid_col = value("OpULessThan", boolean, col + ' ' + constant(cols));
                const auto valid = value("OpLogicalAnd", boolean, valid_row + ' ' + valid_col);
                const auto destination = matrix_pointer(scratch, index, true);
                selection(valid, [&] {
                    const auto offset = value("OpIAdd", u32,
                        value("OpIMul", u32, row + ' ' + constant(cols)) + ' ' + col);
                    const auto source = load(f32, array_pointer(true, shared, offset));
                    store(destination, result("OpFConvert", half_type, source));
                }, [&] { store(destination, zero(half_type)); });
            });
        };
        fill(matrix_a, dot.shared_a, dot.m, dot.k, layout->m, layout->k);
        fill(matrix_b, dot.shared_b, dot.k, dot.n, layout->k, layout->n);
        matrix_barrier();
        const auto subgroup = load(u32, subgroup_id);
        const auto columns = layout->n/mode.n;
        indexed_loop(subgroup, (layout->m/mode.m)*columns, dot.group_size/mode.subgroup_size,
            [&](const auto &tile) {
                const auto row = value("OpIMul", u32,
                    value("OpUDiv", u32, tile + ' ' + constant(columns)) + ' ' + constant(mode.m));
                const auto col = value("OpIMul", u32,
                    value("OpUMod", u32, tile + ' ' + constant(columns)) + ' ' + constant(mode.n));
                const auto a_base = value("OpIMul", u32, row + ' ' + constant(layout->k));
                const auto c_base = value("OpIAdd", u32,
                    value("OpIMul", u32, row + ' ' + constant(layout->n)) + ' ' + col);
                const auto entry = current_block;
                const auto header = id(), begin = id(), cont = id(), merge = id();
                const auto k = id(), next_k = id(), acc = id(), next_acc = id();
                branch(header); label(header);
                body << k << " = OpPhi " << type(u32) << ' ' << constant(0) << ' ' << entry << ' '
                     << next_k << ' ' << cont << '\n';
                body << acc << " = OpPhi " << matrix_c_type << ' ' << matrix_zero << ' ' << entry << ' '
                     << next_acc << ' ' << cont << '\n';
                const auto condition = value("OpULessThan", boolean, k + ' ' + constant(layout->k));
                body << "OpLoopMerge " << merge << ' ' << cont << " None\nOpBranchConditional "
                     << condition << ' ' << begin << ' ' << merge << '\n';
                label(begin);
                const auto a_index = value("OpIAdd", u32, a_base + ' ' + k);
                const auto b_index = value("OpIAdd", u32,
                    value("OpIMul", u32, k + ' ' + constant(layout->n)) + ' ' + col);
                const auto av = result("OpCooperativeMatrixLoadKHR", matrix_a_type,
                    matrix_pointer(matrix_a, a_index, true) + ' ' + constant(0) + ' ' + constant(layout->k));
                const auto bv = result("OpCooperativeMatrixLoadKHR", matrix_b_type,
                    matrix_pointer(matrix_b, b_index, true) + ' ' + constant(0) + ' ' + constant(layout->n));
                body << next_acc << " = OpCooperativeMatrixMulAddKHR " << matrix_c_type << ' '
                     << av << ' ' << bv << ' ' << acc << '\n';
                branch(cont); label(cont);
                body << next_k << " = OpIAdd " << type(u32) << ' ' << k << ' ' << constant(mode.k) << '\n';
                branch(header); label(merge);
                const auto destination = matrix_pointer(matrix_output, c_base, false);
                body << "OpCooperativeMatrixStoreKHR " << destination << ' ' << acc << ' ' << constant(0)
                     << ' ' << constant(layout->n) << '\n';
            });
        matrix_barrier();
        indexed_loop(lane, dot.m*dot.n, dot.group_size, [&](const auto &index) {
            const auto row = value("OpUDiv", u32, index + ' ' + constant(dot.n));
            const auto col = value("OpUMod", u32, index + ' ' + constant(dot.n));
            const auto offset = value("OpIAdd", u32,
                value("OpIMul", u32, row + ' ' + constant(layout->n)) + ' ' + col);
            const auto slot = value("OpUDiv", u32, index + ' ' + constant(dot.group_size));
            store(array_pointer(false, dot.private_output, slot), load(f32, matrix_pointer(matrix_output, offset, false)));
        });
        matrix_barrier();
    }
    void statement(const ir::Statement &s) {
        using K = ir::StatementKind;
        switch (s.kind) {
        case K::declare_local:
            if (immutable_locals[s.operands[0]]) {
                // Evaluate exactly here, even when the initializer reads
                // mutable/resource storage. Never substitute its expression
                // tree at later uses: that would lose the snapshot semantics.
                immutable_values[s.operands[0]] = expression(s.operands[1]);
                break;
            }
            [[fallthrough]];
        case K::assign_local:
            store(locals.at(s.operands[0]), s.operands[1] == ir::invalid_node
                                                ? zero(type(f.node(s.operands[0]).type))
                                                : expression(s.operands[1]));
            break;
        case K::buffer_write: {
            if (float_atomic_buffers.at(s.index)) {
                const auto index = expression(s.operands[0]);
                const auto operand = expression(s.operands[1]);
                store(float_pointer(args.at(s.index), index), operand);
                break;
            }
            const auto t = f.parameters[s.index].element_type;
            auto index = value("OpIMul", u32,
                               expression(s.operands[0]) + ' ' +
                                   constant(static_cast<std::uint32_t>(t.storage_scalar_count())));
            storage_write(t, args[s.index], index, expression(s.operands[1]));
            break;
        }
        case K::texture_write: {
            auto img = result("OpLoad", image_types[s.index], args[s.index]);
            auto coord = expression(s.operands[0]), v = expression(s.operands[1]);
            body << "OpImageWrite " << img << ' ' << coord << ' ' << v << '\n';
            break;
        }
        case K::private_write:
        case K::shared_write: {
            auto p = array_pointer(s.kind == K::shared_write, s.index, expression(s.operands[0]));
            store(p, expression(s.operands[1]));
            break;
        }
        case K::tile_dot:
            tile_dot(s);
            break;
        case K::if_: {
            auto c = expression(s.operands[0]);
            if (select_assignment(s, c)) break;
            std::function<void()> otherwise;
            if (s.else_body != ir::invalid_block && !f.block(s.else_body).statements.empty())
                otherwise = [&] { block(s.else_body); };
            selection(c, [&] { block(s.body); }, otherwise);
            break;
        }
        case K::for_:
        case K::while_:
        case K::loop: {
            const bool for_ = s.kind == K::for_;
            if (for_)
                store(locals[s.operands[0]], expression(s.operands[1]));
            auto header = id(), begin = id(), cont = id(), merge = id();
            branch(header);
            label(header);
            std::string condition = constant(1, boolean);
            if (for_)
                condition = value("OpULessThan", boolean,
                                  expression(s.operands[0]) + ' ' + expression(s.operands[2]));
            else if (s.kind == K::while_)
                condition = expression(s.operands[0]);
            body << "OpLoopMerge " << merge << ' ' << cont << " None\nOpBranchConditional " << condition
                 << ' ' << begin << ' ' << merge << '\n';
            loops.emplace_back(merge, cont);
            label(begin);
            block(s.body);
            branch(cont);
            label(cont);
            if (for_)
                store(locals[s.operands[0]],
                      value("OpIAdd", u32, expression(s.operands[0]) + ' ' + expression(s.operands[3])));
            branch(header);
            loops.pop_back();
            label(merge);
            break;
        }
        case K::break_:
            branch(loops.back().first);
            break;
        case K::continue_:
            branch(loops.back().second);
            break;
        case K::return_:
            body << "OpReturn\n";
            terminated = true;
            break;
        case K::barrier:
            body << "OpControlBarrier " << constant(2) << ' ' << constant(2) << ' ' << constant(0x108)
                 << '\n';
            break;
        case K::set_position:
            store(position, expression(s.operands[0]));
            break;
        case K::set_color:
            store(color, expression(s.operands[0]));
            break;
        case K::set_varying: {
            auto t = varying(s.index).type;
            store(varyings.at(s.index), cast(t, io_type(t), expression(s.operands[0])));
            break;
        }
        case K::expression: {
            const auto &n = f.node(s.operands[0]);
            if (n.kind == ir::NodeKind::trace_closest || n.kind == ir::NodeKind::trace_occluded) {
                trace(n);
            } else if (n.kind == ir::NodeKind::subgroup_sum) {
                const auto operand = expression(n.operands[0]);
                store(locals[n.id], value("OpGroupNonUniformFAdd", f32,
                    constant(3u) + " Reduce " + operand));
            } else if (n.kind == ir::NodeKind::atomic_fetch_add) {
                if (n.type == f32) {
                    const auto index = expression(n.operands[0]);
                    const auto operand = expression(n.operands[1]);
                    const auto p = float_pointer(args.at(n.index), index);
                    store(locals[n.id], value("OpAtomicFAddEXT", f32,
                        p + ' ' + constant(1) + ' ' + constant(0) + ' ' + operand));
                    break;
                }
                auto p = word_pointer(args[n.index], expression(n.operands[0]));
                auto operand = expression(n.operands[1]);
                if (n.type.scalar == S::i32)
                    operand = value("OpBitcast", u32, operand);
                auto v =
                    value("OpAtomicIAdd", u32, p + ' ' + constant(1) + ' ' + constant(0) + ' ' + operand);
                if (n.type.scalar == S::i32)
                    v = value("OpBitcast", i32, v);
                store(locals[n.id], v);
            } else
                (void)expression(s.operands[0]);
            break;
        }
        }
    }
    void trace(const ir::Node &node) {
        const auto packed_origin = expression(node.operands[0]);
        const auto packed_direction = expression(node.operands[1]);
        const auto mask = expression(node.operands[2]);
        const auto origin = value("OpVectorShuffle", {S::f32, 3},
                                  packed_origin + ' ' + packed_origin + " 0 1 2");
        const auto direction = value("OpVectorShuffle", {S::f32, 3},
                                     packed_direction + ' ' + packed_direction + " 0 1 2");
        const auto tmin = extract(f32, packed_origin, 3);
        const auto tmax = extract(f32, packed_direction, 3);
        const auto accel = result("OpLoad", "%accel_type", args[node.index]);
        const auto &query = ray_queries.at(node.id);
        const auto closest = node.kind == ir::NodeKind::trace_closest;
        // Opaque triangles; occlusion terminates on the first accepted hit.
        body << "OpRayQueryInitializeKHR " << query << ' ' << accel << ' ' << constant(closest ? 1u : 5u)
             << ' ' << mask << ' ' << origin << ' ' << tmin << ' ' << direction << ' ' << tmax << '\n';
        const auto header = id(), cont = id(), merge = id();
        branch(header);
        label(header);
        const auto more = value("OpRayQueryProceedKHR", boolean, query);
        body << "OpLoopMerge " << merge << ' ' << cont << " None\nOpBranchConditional "
             << more << ' ' << cont << ' ' << merge << '\n';
        label(cont);
        branch(header);
        label(merge);
        const auto intersection = value("OpRayQueryGetIntersectionTypeKHR", u32, query + ' ' + constant(1));
        const auto hit = value("OpIEqual", boolean, intersection + ' ' + constant(1));
        store(locals[node.id], hit);
        if (closest) {
            const auto &fields = ray_results.at(node.id);
            store(fields[0], tmax);
            store(fields[1], constant(0xffffffffu));
            store(fields[2], constant(0xffffffffu));
            store(fields[3], zero(type({S::f32, 2})));
            const auto yes = id(), done = id();
            body << "OpSelectionMerge " << done << " None\nOpBranchConditional " << hit << ' ' << yes << ' ' << done << '\n';
            label(yes);
            const auto committed = query + ' ' + constant(1);
            store(fields[0], value("OpRayQueryGetIntersectionTKHR", f32, committed));
            store(fields[1], value("OpRayQueryGetIntersectionInstanceIdKHR", u32, committed));
            store(fields[2], value("OpRayQueryGetIntersectionPrimitiveIndexKHR", u32, committed));
            store(fields[3], value("OpRayQueryGetIntersectionBarycentricsKHR", {S::f32, 2}, committed));
            branch(done);
            label(done);
        }
    }

    void resource(const std::string &n, SpirvResourceKind kind, unsigned binding,
                  bool float_buffer = false) {
        std::string t = float_buffer ? "%floats_block" : "%words_block", storage = "StorageBuffer";
        if (kind == SpirvResourceKind::sampled_image) {
            t = "%texture_sampled";
            storage = "UniformConstant";
        }
        if (kind == SpirvResourceKind::storage_image) {
            t = "%texture_storage";
            storage = "UniformConstant";
        }
        if (kind == SpirvResourceKind::sampler) {
            t = "%sampler_type";
            storage = "UniformConstant";
        }
        if (kind == SpirvResourceKind::acceleration_structure) {
            t = "%accel_type";
            storage = "UniformConstant";
        }
        global(t, storage, n);
        annotations << "OpDecorate " << n << " DescriptorSet " << artifact.descriptor_set << "\nOpDecorate "
                    << n << " Binding " << binding << '\n';
    }

  public:
    Generator(const ir::Function &function, const SpirvOptions &o) : f{function}, options{o} {
        classify_locals();
        if (o.native_tile_matmul) {
            const auto &mode = *o.native_tile_matmul;
            matrices = detail::tile_matrix_storage(function, mode.m, mode.n, mode.k,
                mode.subgroup_size, mode.threadgroup_size, mode.max_shared_bytes);
        } else matrices.layouts.resize(function.tile_dots.size());
        artifact.uses_tile_matmul = matrices.used();
    }
    SpirvArtifact generate() {
        artifact.entry = f.entry;
        uses_ray_query = std::any_of(f.parameters.begin(), f.parameters.end(), [](const auto &parameter) {
            return parameter.kind == ir::ParameterKind::acceleration_structure;
        });
        if (uses_ray_query) {
            declarations << "%accel_type = OpTypeAccelerationStructureKHR\n%ray_query_type = OpTypeRayQueryKHR\n";
        }
        auto uint_type = type(u32), float_type = type(f32), void_type = type({});
        declarations
            << "%fn_type = OpTypeFunction " << void_type << "\n%word_array = OpTypeRuntimeArray " << uint_type
            << "\n%words_block = OpTypeStruct %word_array\n"
            << "%texture_sampled = OpTypeImage " << float_type << " 2D 0 0 0 1 Unknown\n"
            << "%texture_storage = OpTypeImage " << float_type << " 2D 0 0 0 2 Rgba32f\n"
            << "%sampled_image = OpTypeSampledImage %texture_sampled\n%sampler_type = OpTypeSampler\n";
        annotations << "OpDecorate %word_array ArrayStride 4\nOpMemberDecorate %words_block 0 Offset "
                       "0\nOpDecorate %words_block Block\n";
        if (artifact.uses_float_atomic_add) {
            declarations << "%float_array = OpTypeRuntimeArray " << float_type
                         << "\n%floats_block = OpTypeStruct %float_array\n";
            annotations << "OpDecorate %float_array ArrayStride 4\n"
                           "OpMemberDecorate %floats_block 0 Offset 0\n"
                           "OpDecorate %floats_block Block\n";
        }
        artifact.descriptor_set = f.entry == ir::EntryKind::fragment ? 1 : 0;
        const bool writable_buffers = std::any_of(f.parameters.begin(), f.parameters.end(), [](const auto &p) {
            return p.kind == ir::ParameterKind::buffer && p.access != ir::Access::read;
        });
        const bool writable_textures = std::any_of(f.parameters.begin(), f.parameters.end(), [](const auto &p) {
            return p.kind == ir::ParameterKind::texture && p.access != ir::Access::read;
        });
        for (unsigned k = 0; k < f.parameters.size(); ++k) {
            auto &p = f.parameters[k];
            auto kind = SpirvResourceKind::storage_buffer;
            if (p.kind == ir::ParameterKind::sampler)
                kind = SpirvResourceKind::sampler;
            if (p.kind == ir::ParameterKind::acceleration_structure)
                kind = SpirvResourceKind::acceleration_structure;
            if (p.kind == ir::ParameterKind::texture) {
                bool sampled = false, read = false;
                for (auto &n : f.nodes)
                    if (n.index == k) {
                        sampled |= n.kind == ir::NodeKind::texture_sample_level;
                        read |= n.kind == ir::NodeKind::texture_read;
                    }
                if (sampled && (read || p.access != ir::Access::read))
                    throw std::runtime_error{"a sampled texture cannot also use direct read/write access"};
                kind = sampled ? SpirvResourceKind::sampled_image : SpirvResourceKind::storage_image;
            }
            auto n = "%arg" + std::to_string(k);
            resource(n, kind, k, float_atomic_buffers[k]);
            // Runtime bindings may use the same allocation for different parameters.
            // GLSL450 otherwise permits the consumer to assume distinct storage.
            if (p.kind == ir::ParameterKind::buffer || p.kind == ir::ParameterKind::texture)
                annotations << "OpDecorate " << n << " Aliased\n";
            args.push_back(n);
            image_types.push_back(kind == SpirvResourceKind::sampled_image ? "%texture_sampled"
                                                                           : "%texture_storage");
            const auto scalar_bytes = p.element_type.is_void() ? 0u : p.element_type.is_bool() ? 1u : 4u;
            artifact.parameters.push_back(
                {k, kind, p.element_type, p.access, p.element_type.storage_scalar_count() * scalar_bytes,
                 p.element_type.column_stride() * scalar_bytes, p.element_type.is_bool()});
            // NonWritable describes the backing memory for the whole module,
            // not just stores through this parameter. A write via an alias
            // invalidates it. Uniforms and metadata have separate allocations.
            const bool readonly_memory = p.kind == ir::ParameterKind::uniform ||
                (p.access == ir::Access::read &&
                 ((p.kind == ir::ParameterKind::buffer && !writable_buffers) ||
                  (p.kind == ir::ParameterKind::texture && !writable_textures)));
            if ((kind == SpirvResourceKind::storage_buffer || kind == SpirvResourceKind::storage_image) &&
                readonly_memory)
                annotations << "OpDecorate " << n << " NonWritable\n";
        }
        artifact.metadata_binding = static_cast<std::uint32_t>(f.parameters.size());
        resource("%metadata", SpirvResourceKind::storage_buffer, artifact.metadata_binding);
        annotations << "OpDecorate %metadata NonWritable\n";
        if (f.entry == ir::EntryKind::compute) {
            global_id = builtin({S::u32, 3}, "GlobalInvocationId");
            local_id = builtin({S::u32, 3}, "LocalInvocationId");
            group_id = builtin({S::u32, 3}, "WorkgroupId");
            for (const auto &node : f.nodes) {
                if (node.kind == ir::NodeKind::subgroup_size && subgroup_size_id.empty())
                    subgroup_size_id = builtin(u32, "SubgroupSize");
                if (node.kind == ir::NodeKind::subgroup_lane_id && subgroup_lane_id.empty())
                    subgroup_lane_id = builtin(u32, "SubgroupLocalInvocationId");
            }
            for (int k = 0; k < 3; ++k) {
                declarations << "%local" << k << " = OpSpecConstant " << uint_type << " 1\n";
                annotations << "OpDecorate %local" << k << " SpecId " << k << '\n';
            }
        } else {
            if (f.entry == ir::EntryKind::vertex) {
                vertex_id = builtin(i32, "VertexIndex");
                instance_id = builtin(i32, "InstanceIndex");
                position = global(type({S::f32, 4}), "Output");
                annotations << "OpDecorate " << position << " BuiltIn Position\n";
                artifact.vertices_binding = artifact.metadata_binding + 1;
                resource("%vertices", SpirvResourceKind::storage_buffer, *artifact.vertices_binding);
                annotations << "OpDecorate %vertices NonWritable\n";
            } else {
                color = global(type({S::f32, 4}), "Output");
                annotations << "OpDecorate " << color << " Location 0\n";
            }
            for (auto &v : options.varyings) {
                auto n = global(type(io_type(v.type)), f.entry == ir::EntryKind::vertex ? "Output" : "Input");
                varyings[v.logical_location] = n;
                annotations << "OpDecorate " << n << " Location " << v.location << '\n';
                if (v.type.scalar != S::f32)
                    annotations << "OpDecorate " << n << " Flat\n";
            }
        }
        for (auto &a : f.shared_allocations)
            shared_arrays.push_back(global(array_type(a.element_type, a.count), "Workgroup"));
        if (matrices.used()) {
            const auto &mode = *options.native_tile_matmul;
            half_type = id(); declarations << half_type << " = OpTypeFloat 16\n";
            const auto scope = constant(3), m = constant(mode.m), n = constant(mode.n), k = constant(mode.k);
            const auto a_use = constant(0), b_use = constant(1), c_use = constant(2);
            matrix_a_type = id(); matrix_b_type = id(); matrix_c_type = id();
            declarations << matrix_a_type << " = OpTypeCooperativeMatrixKHR " << half_type << ' '
                         << scope << ' ' << m << ' ' << k << ' ' << a_use << '\n';
            declarations << matrix_b_type << " = OpTypeCooperativeMatrixKHR " << half_type << ' '
                         << scope << ' ' << k << ' ' << n << ' ' << b_use << '\n';
            declarations << matrix_c_type << " = OpTypeCooperativeMatrixKHR " << float_type << ' '
                         << scope << ' ' << m << ' ' << n << ' ' << c_use << '\n';
            matrix_zero = id(); const auto float_zero = zero(float_type);
            declarations << matrix_zero << " = OpConstantComposite " << matrix_c_type << ' ' << float_zero << '\n';
            matrix_a = global(array_type(half_type, matrices.a), "Workgroup");
            matrix_b = global(array_type(half_type, matrices.b), "Workgroup");
            matrix_output = global(array_type(f32, matrices.output), "Workgroup");
            subgroup_id = builtin(u32, "SubgroupId");
        }
        body << "%main = OpFunction " << void_type << " None %fn_type\n";
        label(id());
        locals.resize(f.nodes.size());
        for (auto &n : f.nodes)
            if (n.kind == ir::NodeKind::local || ir::is_collective(n.kind) || n.kind == ir::NodeKind::atomic_fetch_add ||
                n.kind == ir::NodeKind::trace_closest || n.kind == ir::NodeKind::trace_occluded) {
                if (n.kind == ir::NodeKind::local && immutable_locals[n.id]) continue;
                auto p = pointer(type(n.type), "Function");
                locals[n.id] = id();
                body << locals[n.id] << " = OpVariable " << p << " Function\n";
                ++artifact.local_storage.function_variables;
            }
        for (const auto &n : f.nodes) {
            if (n.kind == ir::NodeKind::trace_closest || n.kind == ir::NodeKind::trace_occluded) {
                const auto p = pointer("%ray_query_type", "Function");
                const auto query = id();
                body << query << " = OpVariable " << p << " Function\n";
                ++artifact.local_storage.function_variables;
                ray_queries[n.id] = query;
                if (n.kind == ir::NodeKind::trace_closest) {
                    constexpr std::array<T, 4> field_types{f32, u32, u32, T{S::f32, 2}};
                    auto &fields = ray_results[n.id];
                    for (std::size_t i = 0; i < fields.size(); ++i) {
                        const auto field_pointer = pointer(type(field_types[i]), "Function");
                        fields[i] = id();
                        body << fields[i] << " = OpVariable " << field_pointer << " Function\n";
                        ++artifact.local_storage.function_variables;
                    }
                }
            }
        }
        for (auto &a : f.private_allocations) {
            auto t = array_type(a.element_type, a.count), p = pointer(t, "Function"), n = id();
            body << n << " = OpVariable " << p << " Function " << zero(t) << '\n';
            ++artifact.local_storage.function_variables;
            private_arrays.push_back(n);
        }
        if (!position.empty())
            store(position, zero(type({S::f32, 4})));
        if (!color.empty())
            store(color, zero(type({S::f32, 4})));
        if (f.entry == ir::EntryKind::vertex)
            for (auto &v : options.varyings)
                store(varyings.at(v.logical_location), zero(type(io_type(v.type))));
        if (f.entry == ir::EntryKind::compute && ir::detail::requires_full_threadgroups(f)) {
            // Runtime enforces full groups for this execution model. Wrapping
            // nested barriers in a lane-dependent active selection would
            // invalidate uniform control flow, even when every lane is active.
            block(f.entry_block);
        } else if (f.entry == ir::EntryKind::compute) {
            auto gid = load({S::u32, 3}, global_id);
            active = constant(1, boolean);
            for (unsigned k = 0; k < 3; ++k) {
                auto valid = value("OpULessThan", boolean,
                                   extract(u32, gid, k) + ' ' + word("%metadata", constant(k)));
                active = value("OpLogicalAnd", boolean, active + ' ' + valid);
            }
            const auto &statements = f.block(f.entry_block).statements;
            std::size_t start = 0;
            for (std::size_t k = 0; k <= statements.size(); ++k) {
                if (k != statements.size() && statements[k].kind != ir::StatementKind::barrier)
                    continue;
                if (start != k)
                    selection(active, [&] {
                        for (auto j = start; j < k && !terminated; ++j)
                            statement(statements[j]);
                    });
                if (k != statements.size())
                    statement(statements[k]);
                start = k + 1;
            }
        } else
            block(f.entry_block);
        if (!terminated)
            body << "OpReturn\n";
        body << "OpFunctionEnd\n";
        std::ostringstream module;
        module << "OpCapability Shader\nOpCapability ImageQuery\n";
        if (ir::has_subgroup_nodes(f) || matrices.used()) module << "OpCapability GroupNonUniform\n";
        if (matrices.used()) module << "OpCapability Float16\nOpCapability VulkanMemoryModel\n"
            "OpCapability CooperativeMatrixKHR\nOpExtension \"SPV_KHR_cooperative_matrix\"\n";
        if (ir::has_collectives(f)) module << "OpCapability GroupNonUniformArithmetic\n";
        if (artifact.uses_float_atomic_add)
            module << "OpCapability AtomicFloat32AddEXT\n";
        if (uses_ray_query) { module << "OpCapability RayQueryKHR\nOpExtension \"SPV_KHR_ray_query\"\n"; }
        if (artifact.uses_float_atomic_add)
            module << "OpExtension \"SPV_EXT_shader_atomic_float_add\"\n";
        if (uses_math) { module << "%glsl = OpExtInstImport \"GLSL.std.450\"\n"; }
        module << (matrices.used() ? "OpMemoryModel Logical Vulkan\n" : "OpMemoryModel Logical GLSL450\n")
               << "OpEntryPoint "
               << (f.entry == ir::EntryKind::compute  ? "GLCompute"
                   : f.entry == ir::EntryKind::vertex ? "Vertex"
                                                      : "Fragment")
               << " %main \"main\"";
        for (auto &v : interfaces)
            module << ' ' << v;
        module << '\n';
        if (f.entry == ir::EntryKind::compute)
            module << "OpExecutionModeId %main LocalSizeId %local0 %local1 %local2\n";
        if (f.entry == ir::EntryKind::fragment)
            module << "OpExecutionMode %main OriginUpperLeft\n";
        module << annotations.str() << declarations.str() << body.str();
        artifact.assembly = module.str();
        return std::move(artifact);
    }
};
} // namespace

std::expected<SpirvArtifact, Error> compile_spirv(const ir::Function &function, const SpirvOptions &options) {
    if (auto valid = ir::validate(function); !valid)
        return std::unexpected(valid.error());
    SpirvArtifact artifact;
    try {
        artifact = Generator{function, options}.generate();
    } catch (const std::exception &e) {
        return std::unexpected(Error{.code = ErrorCode::compilation_failed, .message = e.what()});
    }
    spvtools::SpirvTools tools{SPV_ENV_VULKAN_1_3};
    std::string diagnostic;
    tools.SetMessageConsumer(
        [&](spv_message_level_t, const char *, const spv_position_t &p, const char *message) {
            diagnostic += std::to_string(p.line + 1) + ": " + message + '\n';
        });
    if (!tools.Assemble(artifact.assembly, &artifact.words) || !tools.Validate(artifact.words)) {
        return std::unexpected(Error{.code = ErrorCode::compilation_failed,
                                     .message = "generated SPIR-V failed validation: " + diagnostic,
                                     .generated_source = artifact.assembly});
    }
    tools.Disassemble(artifact.words, &artifact.assembly, SPV_BINARY_TO_TEXT_OPTION_FRIENDLY_NAMES);
    return artifact;
}
} // namespace runes::codegen
