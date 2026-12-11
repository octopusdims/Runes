#include "msl_ray.hpp"
#include "raytracing/curve_program.hpp"
#include <sstream>
#include <stdexcept>

namespace runes::codegen::detail {
namespace {
using namespace raytracing::detail;
class MslCurveEmitter final : public CurveEmitter {
    unsigned next{};
    unsigned depth{1};
    std::ostringstream out;
    static const char *type(CurveScalar kind) {
        return kind == CurveScalar::real ? "float" : kind == CurveScalar::integer ? "uint" : "bool";
    }
    std::string name() { return "curve_v" + std::to_string(next++); }
    void line(const std::string &text) { out << std::string(depth * 4, ' ') << text << '\n'; }

  public:
    std::string source() const { return out.str(); }
    CurveValue real(float x) override {
        std::ostringstream literal;
        literal << std::hexfloat << x << 'f';
        return {this, CurveScalar::real, literal.str()};
    }
    CurveValue integer(std::uint32_t x) override { return {this, CurveScalar::integer, std::to_string(x) + 'u'}; }
    CurveValue local(CurveValue value) override {
        const auto id = name();
        line(std::string(type(value.type)) + " " + id + " = " + value.name + ";");
        return {this, value.type, id, true};
    }
    void assign(CurveValue target, CurveValue value) override { line(target.name + " = " + value.name + ";"); }
    CurveArray array(CurveScalar kind, unsigned count) override {
        const auto id = name();
        line(std::string(type(kind)) + " " + id + "[" + std::to_string(count) + "];");
        return {kind, id};
    }
    CurveValue read(CurveArray array, CurveValue index) override {
        const auto id = name();
        line(std::string("const ") + type(array.type) + " " + id + " = " + array.name + "[" + index.name + "];");
        return {this, array.type, id};
    }
    void write(CurveArray array, CurveValue index, CurveValue value) override {
        line(array.name + "[" + index.name + "] = " + value.name + ";");
    }
    void if_(CurveValue condition, const std::function<void()> &yes, const std::function<void()> &no = {}) override {
        line("if (" + condition.name + ") {");
        ++depth;
        yes();
        --depth;
        if (no) {
            line("} else {");
            ++depth;
            no();
            --depth;
        }
        line("}");
    }
    void loop(const std::function<CurveValue()> &condition, const std::function<void()> &body) override {
        line("while (true) {");
        ++depth;
        const auto test = condition();
        line("if (!(" + test.name + ")) break;");
        body();
        --depth;
        line("}");
    }
    CurveValue operation(CurveOp op, std::span<const CurveValue> args) override {
        const auto &a = args[0].name;
        const auto b = args.size() > 1 ? args[1].name : std::string{};
        auto kind = args[0].type;
        std::string expression;
        switch (op) {
        case CurveOp::add:
            expression = a + " + " + b;
            break;
        case CurveOp::sub:
            expression = a + " - " + b;
            break;
        case CurveOp::mul:
            expression = a + " * " + b;
            break;
        case CurveOp::div:
            expression = a + " / " + b;
            break;
        case CurveOp::less:
            kind = CurveScalar::boolean;
            expression = a + " < " + b;
            break;
        case CurveOp::less_equal:
            kind = CurveScalar::boolean;
            expression = a + " <= " + b;
            break;
        case CurveOp::equal:
            kind = CurveScalar::boolean;
            expression = a + " == " + b;
            break;
        case CurveOp::and_:
            kind = CurveScalar::boolean;
            expression = a + " && " + b;
            break;
        case CurveOp::or_:
            kind = CurveScalar::boolean;
            expression = a + " || " + b;
            break;
        case CurveOp::not_:
            kind = CurveScalar::boolean;
            expression = "!" + a;
            break;
        case CurveOp::min:
            expression = "min(" + a + ", " + b + ")";
            break;
        case CurveOp::max:
            expression = "max(" + a + ", " + b + ")";
            break;
        case CurveOp::abs:
            expression = "abs(" + a + ")";
            break;
        case CurveOp::sqrt:
            expression = "sqrt(" + a + ")";
            break;
        case CurveOp::select:
            kind = args[1].type;
            expression = a + " ? " + b + " : " + args[2].name;
            break;
        }
        const auto id = name();
        line(std::string("const ") + type(kind) + " " + id + " = " + expression + ";");
        return {this, kind, id};
    }
};
} // namespace

std::string msl_curve_intersection_helper() {
    MslCurveEmitter emitter;
    CurveControls center, width;
    CurveVector origin, direction;
    for (unsigned i = 0; i != 4; ++i)
        for (unsigned a = 0; a != 4; ++a) {
            center[i][a] = {&emitter, CurveScalar::real, "p" + std::to_string(i) + "[" + std::to_string(a) + "]"};
            width[i][a] = {&emitter, CurveScalar::real, "w" + std::to_string(i) + "[" + std::to_string(a) + "]"};
        }
    for (unsigned a = 0; a != 4; ++a) {
        origin[a] = {&emitter, CurveScalar::real, "origin_tmin[" + std::to_string(a) + "]"};
        direction[a] = {&emitter, CurveScalar::real, "direction_tmax[" + std::to_string(a) + "]"};
    }
    const CurveValue ribbon{&emitter, CurveScalar::boolean, "ribbon"};
    const auto result =
        emit_curve_intersection(emitter, center, width, origin, direction, origin[3], direction[3], ribbon);
    return std::string{"#if __METAL_VERSION__ >= 310\ninline float4 runes_intersect_curve(\n"} +
           "    float4 p0, float4 p1, float4 p2, float4 p3,\n" + "    float4 w0, float4 w1, float4 w2, float4 w3,\n" +
           "    float4 origin_tmin, float4 direction_tmax, bool ribbon) {\n" + emitter.source() + "    return float4(" +
           result[0].name + ", " + result[1].name + ", " + result[2].name + ", " + result[3].name + ");\n}\n#endif\n\n";
}
} // namespace runes::codegen::detail
