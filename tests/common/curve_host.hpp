#pragma once
#include "raytracing/curve_data.hpp"
#include "raytracing/curve_program.hpp"
#include <cmath>
#include <stdexcept>
#include <vector>

namespace runes::tests {
class CurveHost final : public raytracing::detail::CurveEmitter {
    using V = raytracing::detail::CurveValue;
    using K = raytracing::detail::CurveScalar;
    using O = raytracing::detail::CurveOp;
    using A = raytracing::detail::CurveArray;
    struct Slot {
        float f{};
        std::uint32_t i{};
        bool b{};
    };
    std::vector<Slot> values;
    std::vector<std::vector<Slot>> arrays;
    V value(K type, Slot slot) {
        values.push_back(slot);
        return {this, type, std::to_string(values.size() - 1), false};
    }
    Slot get(V v) const { return values.at(std::stoul(v.name)); }

  public:
    float get_real(V v) const { return get(v).f; }
    V real(float x) override { return value(K::real, {.f = x}); }
    V integer(std::uint32_t x) override { return value(K::integer, {.i = x}); }
    V local(V x) override {
        auto v = value(x.type, get(x));
        v.variable = true;
        return v;
    }
    void assign(V x, V y) override { values.at(std::stoul(x.name)) = get(y); }
    A array(K type, unsigned count) override {
        arrays.emplace_back(count);
        return {type, std::to_string(arrays.size() - 1)};
    }
    V read(A a, V index) override { return value(a.type, arrays.at(std::stoul(a.name)).at(get(index).i)); }
    void write(A a, V index, V x) override { arrays.at(std::stoul(a.name)).at(get(index).i) = get(x); }
    void if_(V condition, const std::function<void()> &yes, const std::function<void()> &no = {}) override {
        if (get(condition).b)
            yes();
        else if (no)
            no();
    }
    void loop(const std::function<V()> &condition, const std::function<void()> &body) override {
        const auto scope = values.size();
        std::size_t iterations = 0;
        while (get(condition()).b) {
            if (++iterations > 16384)
                throw std::runtime_error{"curve test exceeded bounded subdivision traversal"};
            body();
            values.resize(scope);
        }
        values.resize(scope);
    }
    V operation(O op, std::span<const V> args) override {
        const auto a = get(args[0]), b = args.size() > 1 ? get(args[1]) : Slot{};
        const auto kind = args[0].type;
        Slot result{};
        auto type = kind;
        switch (op) {
        case O::select:
            return value(args[1].type, get(args[a.b ? 1 : 2]));
        case O::add:
            if (kind == K::real)
                result.f = a.f + b.f;
            else
                result.i = a.i + b.i;
            break;
        case O::sub:
            if (kind == K::real)
                result.f = a.f - b.f;
            else
                result.i = a.i - b.i;
            break;
        case O::mul:
            if (kind == K::real)
                result.f = a.f * b.f;
            else
                result.i = a.i * b.i;
            break;
        case O::div:
            if (kind == K::real)
                result.f = a.f / b.f;
            else
                result.i = a.i / b.i;
            break;
        case O::less:
            type = K::boolean;
            result.b = kind == K::real ? a.f < b.f : a.i < b.i;
            break;
        case O::less_equal:
            type = K::boolean;
            result.b = kind == K::real ? a.f <= b.f : a.i <= b.i;
            break;
        case O::equal:
            type = K::boolean;
            result.b = kind == K::real ? a.f == b.f : kind == K::integer ? a.i == b.i : a.b == b.b;
            break;
        case O::and_:
            type = K::boolean;
            result.b = a.b && b.b;
            break;
        case O::or_:
            type = K::boolean;
            result.b = a.b || b.b;
            break;
        case O::not_:
            type = K::boolean;
            result.b = !a.b;
            break;
        case O::min:
            result.f = std::fmin(a.f, b.f);
            break;
        case O::max:
            result.f = std::fmax(a.f, b.f);
            break;
        case O::abs:
            result.f = std::abs(a.f);
            break;
        case O::sqrt:
            result.f = std::sqrt(a.f);
            break;
        }
        return value(type, result);
    }
};

inline float4 intersect_curve(const raytracing::detail::CurveSpan &span, float3 origin, float3 direction,
                              float minimum = 0.f, float maximum = 10.f) {
    using namespace raytracing::detail;
    CurveHost g;
    CurveControls center, width;
    CurveVector o, d;
    for (unsigned i = 0; i != 4; ++i)
        for (unsigned a = 0; a != 4; ++a) {
            center[i][a] = g.real(span.center[i][a]);
            width[i][a] = g.real(span.width[i][a]);
        }
    for (unsigned a = 0; a != 4; ++a) {
        o[a] = g.real(a < 3 ? origin[a] : 0.f);
        d[a] = g.real(a < 3 ? direction[a] : 0.f);
    }
    const auto value = emit_curve_intersection(g, center, width, o, d, g.real(minimum), g.real(maximum),
                                               g.integer(span.ribbon ? 1 : 0) == g.integer(1));
    return {g.get_real(value[0]), g.get_real(value[1]), g.get_real(value[2]), g.get_real(value[3])};
}
} // namespace runes::tests
