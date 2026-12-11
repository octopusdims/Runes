#include "spirv_generator.hpp"
#include "raytracing/curve_program.hpp"
#include <bit>

namespace runes::codegen::detail {
using namespace raytracing::detail;
class SpirvCurveEmitter final : public CurveEmitter {
    SpirvGenerator &g;
    std::ostringstream variables;
    static T type(CurveScalar kind) {
        return kind == CurveScalar::real ? f32 : kind == CurveScalar::integer ? u32 : boolean;
    }

  public:
    explicit SpirvCurveEmitter(SpirvGenerator &generator) : g{generator} {}
    std::string declarations() const { return variables.str(); }
    std::string read(CurveValue value) { return value.variable ? g.load(type(value.type), value.name) : value.name; }
    CurveValue real(float x) override {
        return {this, CurveScalar::real, g.constant(std::bit_cast<std::uint32_t>(x), f32)};
    }
    CurveValue integer(std::uint32_t x) override { return {this, CurveScalar::integer, g.constant(x)}; }
    CurveValue local(CurveValue value) override {
        const auto id = g.id();
        variables << id << " = OpVariable " << g.pointer(g.type(type(value.type)), "Function") << " Function\n";
        ++g.artifact.local_storage.function_variables;
        g.store(id, read(value));
        return {this, value.type, id, true};
    }
    void assign(CurveValue target, CurveValue value) override { g.store(target.name, read(value)); }
    CurveArray array(CurveScalar kind, unsigned count) override {
        const auto id = g.id();
        variables << id << " = OpVariable " << g.pointer(g.array_type(type(kind), count), "Function") << " Function\n";
        ++g.artifact.local_storage.function_variables;
        return {kind, id};
    }
    CurveValue read(CurveArray array, CurveValue index) override {
        const auto pointer =
            g.result("OpAccessChain", g.pointer(g.type(type(array.type)), "Function"), array.name + ' ' + read(index));
        return {this, array.type, g.load(type(array.type), pointer)};
    }
    void write(CurveArray array, CurveValue index, CurveValue value) override {
        const auto pointer =
            g.result("OpAccessChain", g.pointer(g.type(type(array.type)), "Function"), array.name + ' ' + read(index));
        g.store(pointer, read(value));
    }
    void if_(CurveValue condition, const std::function<void()> &yes, const std::function<void()> &no = {}) override {
        g.selection(read(condition), yes, no);
    }
    void loop(const std::function<CurveValue()> &condition, const std::function<void()> &body) override {
        const auto header = g.id(), enter = g.id(), cont = g.id(), merge = g.id();
        g.branch(header);
        g.label(header);
        const auto test = read(condition());
        g.body << "OpLoopMerge " << merge << ' ' << cont << " None\nOpBranchConditional " << test << ' ' << enter << ' '
               << merge << '\n';
        g.label(enter);
        body();
        g.branch(cont);
        g.label(cont);
        g.branch(header);
        g.label(merge);
    }
    CurveValue operation(CurveOp op, std::span<const CurveValue> args) override {
        const auto a = read(args[0]), b = args.size() > 1 ? read(args[1]) : std::string{};
        const auto floating = args[0].type == CurveScalar::real;
        auto kind = args[0].type;
        std::string opcode, operands = a + ' ' + b;
        switch (op) {
        case CurveOp::add:
            opcode = floating ? "OpFAdd" : "OpIAdd";
            break;
        case CurveOp::sub:
            opcode = floating ? "OpFSub" : "OpISub";
            break;
        case CurveOp::mul:
            opcode = floating ? "OpFMul" : "OpIMul";
            break;
        case CurveOp::div:
            opcode = floating ? "OpFDiv" : "OpUDiv";
            break;
        case CurveOp::less:
            kind = CurveScalar::boolean;
            opcode = floating ? "OpFOrdLessThan" : "OpULessThan";
            break;
        case CurveOp::less_equal:
            kind = CurveScalar::boolean;
            opcode = floating ? "OpFOrdLessThanEqual" : "OpULessThanEqual";
            break;
        case CurveOp::equal:
            kind = CurveScalar::boolean;
            opcode = floating ? "OpFOrdEqual" : args[0].type == CurveScalar::boolean ? "OpLogicalEqual" : "OpIEqual";
            break;
        case CurveOp::and_:
            kind = CurveScalar::boolean;
            opcode = "OpLogicalAnd";
            break;
        case CurveOp::or_:
            kind = CurveScalar::boolean;
            opcode = "OpLogicalOr";
            break;
        case CurveOp::not_:
            kind = CurveScalar::boolean;
            opcode = "OpLogicalNot";
            operands = a;
            break;
        case CurveOp::select:
            kind = args[1].type;
            opcode = "OpSelect";
            operands += ' ' + read(args[2]);
            break;
        case CurveOp::min:
        case CurveOp::max:
        case CurveOp::abs:
        case CurveOp::sqrt:
            opcode = "OpExtInst";
            g.uses_math = true;
            operands = std::string{"%glsl "} +
                       (op == CurveOp::min   ? "FMin "
                        : op == CurveOp::max ? "FMax "
                        : op == CurveOp::abs ? "FAbs "
                                             : "Sqrt ") +
                       a;
            if (args.size() > 1)
                operands += ' ' + b;
            break;
        }
        return {this, kind, g.value(opcode, type(kind), operands)};
    }
};

void SpirvGenerator::emit_curve_function() {
    curve_function = id();
    const auto function_type = id(), vector_type = type({S::f32, 4}), boolean_type = type(boolean);
    declarations << function_type << " = OpTypeFunction " << vector_type;
    for (unsigned i = 0; i != 10; ++i)
        declarations << ' ' << vector_type;
    declarations << ' ' << boolean_type << '\n';
    body << curve_function << " = OpFunction " << vector_type << " None " << function_type << '\n';
    std::array<std::string, 11> parameters;
    for (unsigned i = 0; i != 11; ++i) {
        parameters[i] = id();
        body << parameters[i] << " = OpFunctionParameter " << (i == 10 ? type(boolean) : vector_type) << '\n';
    }
    label(id());
    const auto prefix = body.str();
    body.str({});
    body.clear();
    SpirvCurveEmitter emitter{*this};
    CurveControls center, width;
    CurveVector origin, direction;
    for (unsigned i = 0; i != 4; ++i)
        for (unsigned a = 0; a != 4; ++a) {
            center[i][a] = {&emitter, CurveScalar::real, extract(f32, parameters[i], a)};
            width[i][a] = {&emitter, CurveScalar::real, extract(f32, parameters[i + 4], a)};
        }
    for (unsigned a = 0; a != 4; ++a) {
        origin[a] = {&emitter, CurveScalar::real, extract(f32, parameters[8], a)};
        direction[a] = {&emitter, CurveScalar::real, extract(f32, parameters[9], a)};
    }
    const auto hit = emit_curve_intersection(emitter, center, width, origin, direction, origin[3], direction[3],
                                             {&emitter, CurveScalar::boolean, parameters[10]});
    std::string components;
    for (const auto &component : hit) {
        if (!components.empty())
            components += ' ';
        components += emitter.read(component);
    }
    const auto result = value("OpCompositeConstruct", {S::f32, 4}, components);
    body << "OpReturnValue " << result << "\nOpFunctionEnd\n";
    const auto instructions = body.str();
    body.str({});
    body.clear();
    body << prefix << emitter.declarations() << instructions;
}

std::string SpirvGenerator::curve_word(const std::string &buffer, const std::string &index) {
    const auto p =
        result("OpAccessChain", pointer(type(u32), "PhysicalStorageBuffer"), buffer + ' ' + constant(0) + ' ' + index);
    return value("OpLoad", u32, p + " Aligned 4");
}
std::string SpirvGenerator::curve_vector(const std::string &buffer, const std::string &index) {
    const auto p =
        result("OpAccessChain", pointer(type(u32), "PhysicalStorageBuffer"), buffer + ' ' + constant(0) + ' ' + index);
    const auto v = result("OpBitcast", pointer(type({S::f32, 4}), "PhysicalStorageBuffer"), p);
    return value("OpLoad", {S::f32, 4}, v + " Aligned 16");
}
std::string SpirvGenerator::curve_candidate(std::uint32_t parameter, const std::string &query,
                                            const std::string &minimum, const std::string &maximum) {
    const auto table_offset = word("%metadata", constant(4 + parameter));
    const auto pointer_type = pointer("%words_block", "PhysicalStorageBuffer");
    const auto table_address = value("OpCompositeConstruct", {S::u32, 2},
                                     word("%metadata", table_offset) + ' ' + word("%metadata", add(table_offset, 1)));
    const auto table = result("OpBitcast", pointer_type, table_address);
    const auto candidate = query + ' ' + constant(0);
    const auto instance = value("OpRayQueryGetIntersectionInstanceIdKHR", u32, candidate);
    const auto entry = value("OpIMul", u32, instance + ' ' + constant(4));
    const auto data_address =
        value("OpCompositeConstruct", {S::u32, 2}, curve_word(table, entry) + ' ' + curve_word(table, add(entry, 1)));
    const auto data = result("OpBitcast", pointer_type, data_address);
    const auto stride = curve_word(table, add(entry, 2));
    const auto primitive = value("OpRayQueryGetIntersectionPrimitiveIndexKHR", u32, candidate);
    const auto base = value("OpIMul", u32, primitive + ' ' + stride);
    const auto ribbon = value("OpINotEqual", boolean, curve_word(data, base) + ' ' + constant(0));
    std::array<std::string, 8> controls;
    for (unsigned i = 0; i != 4; ++i)
        controls[i] = curve_vector(data, add(base, 4 * (i + 1)));
    const auto yes = id(), no = id(), merge = id();
    body << "OpSelectionMerge " << merge << " None\nOpBranchConditional " << ribbon << ' ' << yes << ' ' << no << '\n';
    label(yes);
    std::array<std::string, 4> widths;
    for (unsigned i = 0; i != 4; ++i)
        widths[i] = curve_vector(data, add(base, 4 * (i + 5)));
    branch(merge);
    label(no);
    branch(merge);
    label(merge);
    for (unsigned i = 0; i != 4; ++i)
        controls[i + 4] = value("OpPhi", {S::f32, 4}, widths[i] + ' ' + yes + ' ' + zero(type({S::f32, 4})) + ' ' + no);
    const auto origin = value("OpRayQueryGetIntersectionObjectRayOriginKHR", {S::f32, 3}, candidate);
    const auto direction = value("OpRayQueryGetIntersectionObjectRayDirectionKHR", {S::f32, 3}, candidate);
    const auto packed_origin = value("OpCompositeConstruct", {S::f32, 4}, origin + ' ' + minimum);
    const auto packed_direction = value("OpCompositeConstruct", {S::f32, 4}, direction + ' ' + maximum);
    std::string operands = curve_function;
    for (const auto &control : controls)
        operands += ' ' + control;
    return value("OpFunctionCall", {S::f32, 4}, operands + ' ' + packed_origin + ' ' + packed_direction + ' ' + ribbon);
}
} // namespace runes::codegen::detail
