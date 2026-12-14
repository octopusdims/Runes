#pragma once

#include <array>
#include <cstdint>
#include <functional>
#include <span>
#include <string>

namespace runes::raytracing::detail {

// The procedural intersector is emitted by both native GPU code generators.
// This small scalar interface keeps its subdivision, equations and tolerances
// in one place without exposing native ray-query objects to the public DSL.
enum class CurveScalar { real, integer, boolean };
enum class CurveOp { add, sub, mul, div, less, less_equal, equal, and_, or_, not_, min, max, abs, sqrt, select };
class CurveEmitter;
struct CurveValue {
    CurveEmitter *emitter{};
    CurveScalar type{CurveScalar::real};
    std::string name;
    bool variable{};
};
struct CurveArray {
    CurveScalar type;
    std::string name;
};
class CurveEmitter {
  public:
    virtual ~CurveEmitter() = default;
    virtual CurveValue real(float) = 0;
    virtual CurveValue integer(std::uint32_t) = 0;
    virtual CurveValue operation(CurveOp, std::span<const CurveValue>) = 0;
    virtual CurveValue local(CurveValue) = 0;
    virtual void assign(CurveValue, CurveValue) = 0;
    virtual CurveArray array(CurveScalar, unsigned) = 0;
    virtual CurveValue read(CurveArray, CurveValue) = 0;
    virtual void write(CurveArray, CurveValue, CurveValue) = 0;
    virtual void if_(CurveValue, const std::function<void()> &, const std::function<void()> & = {}) = 0;
    virtual void loop(const std::function<CurveValue()> &, const std::function<void()> &) = 0;
};
inline CurveValue curve_op(CurveOp op, CurveValue a, CurveValue b) {
    const std::array args{a, b};
    return a.emitter->operation(op, args);
}
#define RUNES_CURVE_BINARY(symbol, opcode)                                                                             \
    inline CurveValue operator symbol(CurveValue a, CurveValue b) { return curve_op(CurveOp::opcode, a, b); }          \
    inline CurveValue operator symbol(CurveValue a, float b) { return a symbol a.emitter->real(b); }                   \
    inline CurveValue operator symbol(float a, CurveValue b) { return b.emitter->real(a) symbol b; }
RUNES_CURVE_BINARY(+, add)
RUNES_CURVE_BINARY(-, sub)
RUNES_CURVE_BINARY(*, mul)
RUNES_CURVE_BINARY(/, div)
RUNES_CURVE_BINARY(<, less)
RUNES_CURVE_BINARY(<=, less_equal)
RUNES_CURVE_BINARY(==, equal)
RUNES_CURVE_BINARY(&&, and_)
RUNES_CURVE_BINARY(||, or_)
#undef RUNES_CURVE_BINARY
inline CurveValue operator-(CurveValue a) { return a.emitter->real(0.f) - a; }
inline CurveValue operator!(CurveValue a) { return a.emitter->operation(CurveOp::not_, std::span{&a, 1}); }
inline CurveValue curve_abs(CurveValue a) { return a.emitter->operation(CurveOp::abs, std::span{&a, 1}); }
inline CurveValue curve_sqrt(CurveValue a) { return a.emitter->operation(CurveOp::sqrt, std::span{&a, 1}); }
inline CurveValue curve_min(CurveValue a, CurveValue b) { return curve_op(CurveOp::min, a, b); }
inline CurveValue curve_max(CurveValue a, CurveValue b) { return curve_op(CurveOp::max, a, b); }
inline CurveValue curve_select(CurveValue condition, CurveValue yes, CurveValue no) {
    const std::array args{condition, yes, no};
    return condition.emitter->operation(CurveOp::select, args);
}
using CurveVector = std::array<CurveValue, 4>;
using CurveControls = std::array<CurveVector, 4>;
inline CurveValue curve_dot(const CurveVector &a, const CurveVector &b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}
inline CurveVector curve_cross(const CurveVector &a, const CurveVector &b) {
    return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0], a[0].emitter->real(0.f)};
}
inline CurveVector curve_eval(const CurveControls &p, CurveValue u, unsigned derivative = 0) {
    const auto v = 1.f - u;
    CurveVector value;
    for (unsigned a = 0; a != 4; ++a) {
        if (derivative == 0)
            value[a] =
                p[0][a] * v * v * v + 3.f * p[1][a] * v * v * u + 3.f * p[2][a] * v * u * u + p[3][a] * u * u * u;
        else if (derivative == 1)
            value[a] =
                3.f * ((p[1][a] - p[0][a]) * v * v + 2.f * (p[2][a] - p[1][a]) * v * u + (p[3][a] - p[2][a]) * u * u);
        else
            value[a] = 6.f * ((p[2][a] - 2.f * p[1][a] + p[0][a]) * v + (p[3][a] - 2.f * p[2][a] + p[1][a]) * u);
    }
    return value;
}

// Taylor coefficients of the cubic about the leaf midpoint. The solver
// works in offsets from this midpoint, so a small Newton step isn't lost
// to the spacing of representable values of the global parameter.
inline CurveControls curve_polynomial(const CurveControls &p, CurveValue mid) {
    CurveControls c{curve_eval(p, mid), curve_eval(p, mid, 1), curve_eval(p, mid, 2), {}};
    for (unsigned a = 0; a != 4; ++a) {
        c[2][a] = c[2][a] * .5f;
        c[3][a] = (p[3][a] - p[0][a]) - 3.f * (p[2][a] - p[1][a]);
    }
    return c;
}
inline CurveVector curve_local_eval(const CurveControls &c, CurveValue u, unsigned derivative = 0) {
    CurveVector value;
    for (unsigned a = 0; a != 4; ++a) {
        if (derivative == 0)
            value[a] = ((c[3][a] * u + c[2][a]) * u + c[1][a]) * u + c[0][a];
        else if (derivative == 1)
            value[a] = (3.f * c[3][a] * u + 2.f * c[2][a]) * u + c[1][a];
        else
            value[a] = 6.f * c[3][a] * u + 2.f * c[2][a];
    }
    return value;
}

// Inputs are Bezier controls prepared by curve_data.hpp. The result is
// (distance, longitudinal parameter, transverse parameter, hit flag).
inline CurveVector emit_curve_intersection(CurveEmitter &g, CurveControls center, const CurveControls &width,
                                           CurveVector origin, const CurveVector &direction, CurveValue minimum,
                                           CurveValue maximum, CurveValue ribbon) {
    const auto zero = g.real(0.f), one = g.real(1.f);
    for (auto &point : center)
        for (unsigned a = 0; a != 3; ++a)
            point[a] = point[a] - origin[a];
    const auto best = g.local(maximum), best_u = g.local(zero), best_v = g.local(zero), found = g.local(zero);
    const auto count = g.local(g.integer(1));
    const auto lower = g.array(CurveScalar::real, 24), upper = g.array(CurveScalar::real, 24);
    g.write(lower, g.integer(0), zero);
    g.write(upper, g.integer(0), one);
    const auto direction2 = curve_dot(direction, direction);
    g.loop(
        [&] { return g.integer(0) < count; },
        [&] {
            g.assign(count, count - g.integer(1));
            const auto lo = g.read(lower, count), hi = g.read(upper, count), du = hi - lo, mid = (lo + hi) * .5f;
            const auto pl = curve_eval(center, lo), ph = curve_eval(center, hi);
            const auto dl = curve_eval(center, lo, 1), dh = curve_eval(center, hi, 1);
            const auto wl = curve_eval(width, lo), wh = curve_eval(width, hi);
            const auto wdl = curve_eval(width, lo, 1), wdh = curve_eval(width, hi, 1);
            const auto near = g.local(minimum), far = g.local(best), possible = g.local(g.integer(1));
            // The subinterval's Bezier hull bounds the whole surface. Include an
            // outward rounding allowance before intersecting the ray's interval.
            for (unsigned a = 0; a != 3; ++a) {
                const std::array cp{pl[a], pl[a] + du * dl[a] / 3.f, ph[a] - du * dh[a] / 3.f, ph[a]};
                const std::array rp{pl[3], pl[3] + du * dl[3] / 3.f, ph[3] - du * dh[3] / 3.f, ph[3]};
                const std::array wp{wl[a], wl[a] + du * wdl[a] / 3.f, wh[a] - du * wdh[a] / 3.f, wh[a]};
                auto low = cp[0] - curve_select(ribbon, curve_abs(wp[0]), rp[0]);
                auto high = cp[0] + curve_select(ribbon, curve_abs(wp[0]), rp[0]);
                for (unsigned i = 1; i != 4; ++i) {
                    const auto radius = curve_select(ribbon, curve_abs(wp[i]), rp[i]);
                    low = curve_min(low, cp[i] - radius);
                    high = curve_max(high, cp[i] + radius);
                }
                const auto pad = 4e-6f * curve_max(one, curve_max(curve_abs(low), curve_abs(high)));
                low = low - pad;
                high = high + pad;
                g.if_(
                    direction[a] == zero,
                    [&] { g.if_((zero < low) || (high < zero), [&] { g.assign(possible, g.integer(0)); }); },
                    [&] {
                        const auto t0 = low / direction[a], t1 = high / direction[a];
                        g.assign(near, curve_max(near, curve_min(t0, t1)));
                        g.assign(far, curve_min(far, curve_max(t0, t1)));
                    });
            }
            g.if_(!ribbon, [&] {
                // A tube hit must also lie in the normal plane of its center
                // curve. Interval evaluation of dot(ray(t)-P(u), P'(u)) rejects
                // longitudinally distant tube boxes before further subdivision.
                const auto ddl = curve_eval(center, lo, 2);
                auto f_low = zero, f_high = zero;
                for (unsigned a = 0; a != 3; ++a) {
                    const std::array cp{pl[a], pl[a] + du * dl[a] / 3.f, ph[a] - du * dh[a] / 3.f, ph[a]};
                    auto p_low = cp[0], p_high = cp[0];
                    for (unsigned i = 1; i != 4; ++i) {
                        p_low = curve_min(p_low, cp[i]);
                        p_high = curve_max(p_high, cp[i]);
                    }
                    const auto d_middle = dl[a] + du * ddl[a] * .5f;
                    const auto d_low = curve_min(dl[a], curve_min(d_middle, dh[a]));
                    const auto d_high = curve_max(dl[a], curve_max(d_middle, dh[a]));
                    const auto q0 = direction[a] * near, q1 = direction[a] * far;
                    const auto q_low = curve_min(q0, q1) - p_high, q_high = curve_max(q0, q1) - p_low;
                    const std::array products{q_low * d_low, q_low * d_high, q_high * d_low, q_high * d_high};
                    auto product_low = products[0], product_high = products[0];
                    for (unsigned i = 1; i != 4; ++i) {
                        product_low = curve_min(product_low, products[i]);
                        product_high = curve_max(product_high, products[i]);
                    }
                    f_low = f_low + product_low;
                    f_high = f_high + product_high;
                }
                const auto tolerance = 4e-6f * curve_max(one, curve_max(curve_abs(f_low), curve_abs(f_high)));
                g.if_((tolerance < f_low) || (f_high < -tolerance), [&] { g.assign(possible, g.integer(0)); });
            });
            g.if_((possible == g.integer(1)) && (near <= far), [&] {
                g.if_(
                    g.real(1.f / 4096.f) < du,
                    [&] {
                        g.write(lower, count, mid);
                        g.write(upper, count, hi);
                        g.write(lower, count + g.integer(1), lo);
                        g.write(upper, count + g.integer(1), mid);
                        g.assign(count, count + g.integer(2));
                    },
                    [&] {
                        // Shift the ray origin into the surviving interval. In
                        // world-distance coordinates both the discriminant and
                        // the final residual can lose a thin tube's entire radius.
                        const auto base = near + (far - near) * .5f;
                        auto shifted = center;
                        for (unsigned a = 0; a != 3; ++a) {
                            const auto shift = direction[a] * base;
                            for (auto &control : shifted) control[a] = control[a] - shift;
                        }
                        const auto local = curve_polynomial(shifted, mid);
                        const auto &p = local[0], &dp = local[1];
                        const auto tangent2 = curve_dot(dp, dp);
                        const auto valid_tangent = g.real(1e-24f) < tangent2;
                        g.if_(valid_tangent && (g.real(1e-24f) < direction2), [&] {
                            // A local circular cylinder supplies both roots; Newton
                            // solves the actual varying-radius swept surface below.
                            const auto dd = curve_dot(direction, dp) / tangent2;
                            const auto pd = curve_dot(p, dp) / tangent2;
                            CurveVector dperp{}, pperp{};
                            for (unsigned a = 0; a != 3; ++a) {
                                dperp[a] = direction[a] - dd * dp[a];
                                pperp[a] = -p[a] + pd * dp[a];
                            }
                            const auto aa = curve_dot(dperp, dperp), bb = curve_dot(dperp, pperp);
                            const auto cc = curve_dot(pperp, pperp) - p[3] * p[3];
                            const auto discriminant = curve_sqrt(curve_max(zero, bb * bb - aa * cc));
                            for (unsigned root = 0; root != 2; ++root) {
                                const auto u = g.local(zero), v = g.local(zero);
                                const auto t = g.local(curve_dot(p, direction) / direction2);
                                g.if_(!ribbon && (g.real(1e-24f) < aa), [&] {
                                    g.assign(t, (-bb + (root ? discriminant : -discriminant)) / aa);
                                    const auto estimate = (curve_dot(direction, dp) * t - curve_dot(p, dp)) / tangent2;
                                    g.assign(u, curve_min(hi - mid, curve_max(lo - mid, estimate)));
                                });
                                const auto iteration = g.local(g.integer(0));
                                g.loop(
                                    [&] { return iteration < g.integer(8); },
                                    [&] {
                                        const auto point = curve_local_eval(local, u), tangent = curve_local_eval(local, u, 1);
                                        g.if_(
                                            ribbon,
                                            [&] {
                                                const auto offset = curve_eval(width, mid + u), dw = curve_eval(width, mid + u, 1);
                                                CurveVector derivative{}, delta{}, negative_direction{};
                                                for (unsigned a = 0; a != 3; ++a) {
                                                    derivative[a] = tangent[a] + v * dw[a];
                                                    delta[a] = direction[a] * t - point[a] - v * offset[a];
                                                    negative_direction[a] = -direction[a];
                                                }
                                                const auto second = curve_cross(offset, negative_direction);
                                                const auto determinant = curve_dot(derivative, second);
                                                g.if_(g.real(1e-24f) < curve_abs(determinant), [&] {
                                                    const auto delta_u = curve_dot(delta, second) / determinant;
                                                    const auto delta_v =
                                                        curve_dot(derivative, curve_cross(delta, negative_direction)) /
                                                        determinant;
                                                    const auto delta_t =
                                                        curve_dot(derivative, curve_cross(offset, delta)) / determinant;
                                                    g.assign(u, u + delta_u);
                                                    g.assign(v, v + delta_v);
                                                    g.assign(t, t + delta_t);
                                                });
                                            },
                                            [&] {
                                                const auto second = curve_local_eval(local, u, 2);
                                                CurveVector distance{};
                                                for (unsigned a = 0; a != 3; ++a)
                                                    distance[a] = direction[a] * t - point[a];
                                                const auto f = curve_dot(distance, tangent);
                                                const auto h = curve_dot(distance, distance) - point[3] * point[3];
                                                const auto fu =
                                                    curve_dot(distance, second) - curve_dot(tangent, tangent);
                                                const auto ft = curve_dot(direction, tangent);
                                                const auto hu = -2.f * f - 2.f * point[3] * tangent[3];
                                                const auto ht = 2.f * curve_dot(distance, direction);
                                                const auto determinant = fu * ht - ft * hu;
                                                g.if_(g.real(1e-24f) < curve_abs(determinant), [&] {
                                                    const auto delta_u = (h * ft - f * ht) / determinant;
                                                    const auto delta_t = (f * hu - h * fu) / determinant;
                                                    g.assign(u, u + delta_u);
                                                    g.assign(t, t + delta_t);
                                                });
                                            });
                                        g.assign(iteration, iteration + g.integer(1));
                                    });
                                const auto parameter = mid + u, distance_along_ray = base + t;
                                g.if_((lo - 2e-6f <= parameter) && (parameter <= hi + 2e-6f) &&
                                          (g.real(-2e-6f) <= parameter) && (parameter <= 1.f + g.real(2e-6f)) &&
                                          (minimum <= distance_along_ray) && (distance_along_ray <= best),
                                      [&] {
                                          g.assign(u, curve_min(one - mid, curve_max(-mid, u)));
                                          const auto point = curve_local_eval(local, u), tangent = curve_local_eval(local, u, 1);
                                          const auto offset = curve_eval(width, mid + u);
                                          CurveVector distance{}, residual{};
                                          for (unsigned a = 0; a != 3; ++a) {
                                              distance[a] = direction[a] * t - point[a];
                                              residual[a] = distance[a] - v * offset[a];
                                          }
                                          const auto radius2 = point[3] * point[3];
                                          const auto scale = curve_max(g.real(1e-12f), radius2);
                                          const auto round_valid =
                                              (curve_abs(curve_dot(distance, distance) - radius2) <= 1e-5f * scale) &&
                                              (curve_abs(curve_dot(distance, tangent)) <=
                                               1e-5f * curve_sqrt(scale * curve_dot(tangent, tangent)));
                                          const auto ribbon_valid =
                                              (curve_abs(v) <= one) &&
                                              (curve_dot(residual, residual) <=
                                               1e-10f * curve_max(scale, curve_dot(offset, offset)));
                                          g.if_(curve_select(ribbon, ribbon_valid, round_valid), [&] {
                                              g.assign(best, distance_along_ray);
                                              g.assign(best_u, mid + u);
                                              g.assign(best_v, curve_select(ribbon, (v + one) * .5f, zero));
                                              g.assign(found, one);
                                          });
                                      });
                            }
                        });
                    });
            });
        });
    return {best, best_u, best_v, found};
}

} // namespace runes::raytracing::detail
