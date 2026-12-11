#pragma once

#include <runes/math/types.hpp>
#include <runes/error.hpp>
#include <array>
#include <cmath>
#include <expected>
#include <limits>
#include <span>
#include <algorithm>

namespace runes::raytracing::detail {

inline std::expected<void, Error> validate_curves(std::span<const float4> controls,
                                                  std::span<const std::uint32_t> segments,
                                                  std::span<const float3> normals) {
    const auto invalid = [](const char *message) -> std::expected<void, Error> {
        return std::unexpected(Error{.code = ErrorCode::invalid_binding, .message = message});
    };
    constexpr auto maximum = std::numeric_limits<std::uint32_t>::max();
    if (controls.size() < 4 || controls.size() > maximum || segments.empty() || segments.size() >= maximum ||
        (!normals.empty() && normals.size() != controls.size()))
        return invalid("invalid cubic B-spline control, segment or normal count");
    for (const auto &p : controls) {
        for (float x : p.data)
            if (!std::isfinite(x))
                return invalid("non-finite B-spline control");
        if (p[3] < 0.f)
            return invalid("negative B-spline radius");
    }
    for (auto first : segments)
        if (first > controls.size() - 4)
            return invalid("B-spline segment index is outside the control buffer");
    for (const auto &n : normals) {
        for (float x : n.data)
            if (!std::isfinite(x))
                return invalid("non-finite B-spline normal");
        if (n[0] == 0.f && n[1] == 0.f && n[2] == 0.f)
            return invalid("zero B-spline normal");
    }
    return {};
}

// Exact basis conversion, including the radius polynomial. Double intermediates
// avoid overflow when finite controls are close to the float range limit.
inline std::array<float4, 4> bezier_span(std::span<const float4, 4> p) {
    std::array<float4, 4> result{};
    for (unsigned axis = 0; axis != 4; ++axis) {
        const double a = p[0][axis], b = p[1][axis], c = p[2][axis], d = p[3][axis];
        result[0][axis] = static_cast<float>((a + 4. * b + c) / 6.);
        result[1][axis] = static_cast<float>((2. * b + c) / 3.);
        result[2][axis] = static_cast<float>((b + 2. * c) / 3.);
        result[3][axis] = static_cast<float>((b + 4. * c + d) / 6.);
    }
    return result;
}

struct CurveSpan {
    std::array<float4, 4> center;
    // A ribbon is center(u) + v * width(u), -1 <= v <= 1. W is unused.
    std::array<float4, 4> width{};
    float3 lower{}, upper{};
    bool ribbon{};
};

inline std::expected<CurveSpan, Error> prepare_curve_span(std::span<const float4, 4> controls,
                                                          std::span<const float3> normals = {}) {
    CurveSpan result;
    result.center = bezier_span(controls);
    result.ribbon = !normals.empty();
    if (result.ribbon) {
        if (normals.size() != 4)
            return std::unexpected(
                Error{.code = ErrorCode::invalid_binding, .message = "a ribbon span requires four normals"});
        std::array<float4, 4> packed{};
        for (unsigned i = 0; i != 4; ++i)
            for (unsigned a = 0; a != 3; ++a)
                packed[i][a] = normals[i][a];
        const auto n = bezier_span(std::span<const float4, 4>{packed});
        // Match Embree's normal-oriented cubic surface: Hermite interpolation
        // of endpoint offsets r * normalize(N x P'). Its offset derivative
        // includes N' and r', with P'' omitted by the source surface model.
        // See Embree 4.4 RTC_GEOMETRY_TYPE_CURVE and linear_bezier_patch.h.
        for (unsigned end = 0; end != 2; ++end) {
            const unsigned i = end ? 3 : 0;
            const unsigned j = end ? 2 : 1;
            const double sign = end ? -3. : 3.;
            std::array<double, 3> tangent{}, normal{}, dn{}, side{}, ds{};
            for (unsigned a = 0; a != 3; ++a) {
                tangent[a] = sign * (double(result.center[j][a]) - result.center[i][a]);
                normal[a] = n[i][a];
                dn[a] = sign * (double(n[j][a]) - n[i][a]);
            }
            for (unsigned a = 0; a != 3; ++a) {
                const auto b = (a + 1) % 3, c = (a + 2) % 3;
                side[a] = normal[b] * tangent[c] - normal[c] * tangent[b];
                ds[a] = dn[b] * tangent[c] - dn[c] * tangent[b];
            }
            double length2 = 0., projection = 0.;
            for (unsigned a = 0; a != 3; ++a) {
                length2 += side[a] * side[a];
                projection += side[a] * ds[a];
            }
            if (!(length2 > 0.) || !std::isfinite(length2))
                return std::unexpected(
                    Error{.code = ErrorCode::invalid_binding,
                          .message = "ribbon endpoint normal and tangent must define a finite orientation"});
            const double length = std::sqrt(length2);
            const double radius = result.center[i][3];
            const double dr = sign * (double(result.center[j][3]) - radius);
            for (unsigned a = 0; a != 3; ++a) {
                const double axis = side[a] / length;
                const double derivative = (ds[a] - side[a] * projection / length2) / length;
                const double offset = radius * axis;
                result.width[i][a] = static_cast<float>(offset);
                result.width[j][a] = static_cast<float>(offset + (dr * axis + radius * derivative) / sign);
                if (!std::isfinite(result.width[j][a]))
                    return std::unexpected(Error{.code = ErrorCode::invalid_binding,
                                                 .message = "ribbon offset exceeds finite coordinate range"});
            }
        }
    }
    for (unsigned a = 0; a != 3; ++a) {
        double lower = std::numeric_limits<double>::infinity(), upper = -lower;
        for (unsigned i = 0; i != 4; ++i) {
            const double radius = result.ribbon ? std::abs(double(result.width[i][a])) : result.center[i][3];
            lower = std::min(lower, double(result.center[i][a]) - radius);
            upper = std::max(upper, double(result.center[i][a]) + radius);
        }
        // One ULP around zero is subnormal and may flush to zero in native
        // traversal. Give planar ribbons and exact endpoint rays a normal,
        // conservative margin before the final outward rounding.
        const double padding =
            8. * std::numeric_limits<float>::epsilon() * std::max({1., std::abs(lower), std::abs(upper)});
        result.lower[a] = std::nextafter(static_cast<float>(lower - padding), -std::numeric_limits<float>::infinity());
        result.upper[a] = std::nextafter(static_cast<float>(upper + padding), std::numeric_limits<float>::infinity());
        if (!std::isfinite(result.lower[a]) || !std::isfinite(result.upper[a]))
            return std::unexpected(
                Error{.code = ErrorCode::invalid_binding, .message = "curve bounds exceed finite coordinate range"});
    }
    return result;
}

} // namespace runes::raytracing::detail
