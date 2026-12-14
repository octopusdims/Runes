#pragma once

// Standalone host math: no recording builder, runtime, or backend dependencies.
#include <runes/math/types.hpp>
#include <runes/math/geometry.hpp>
#include <runes/math/determinant.hpp>
#include <bit>
#include <cmath>
#include <utility>

namespace runes {
template <std::size_t I, class T, std::size_t N> constexpr T extract(const Vec<T, N> &v) {
    static_assert(I < N);
    return v[I];
}
template <std::size_t I, std::size_t N> constexpr auto extract(const FloatMatrix<N> &m) {
    static_assert(I < N);
    return m.columns[I];
}
template <class T, std::size_t N, class... U>
    requires(sizeof...(U) == N)
constexpr Vec<T, N> make_vector(U... v) {
    return {v...};
}

template <class T, std::size_t N, class F> constexpr Vec<T, N> map_components(Vec<T, N> a, F f) {
    for (std::size_t i = 0; i < N; ++i) a[i] = f(a[i]);
    return a;
}
template <class T, std::size_t N, class F> constexpr Vec<T, N> zip_components(Vec<T, N> a, Vec<T, N> b, F f) {
    for (std::size_t i = 0; i < N; ++i) a[i] = f(a[i], b[i]);
    return a;
}
#define RUNES_HOST_BINARY(OP)                                                                                          \
    template <class T, std::size_t N> constexpr Vec<T, N> operator OP(Vec<T, N> a, Vec<T, N> b) {                      \
        return zip_components(a, b, [](T x, T y) { return x OP y; });                                                  \
    }
RUNES_HOST_BINARY(+)
RUNES_HOST_BINARY(-)
RUNES_HOST_BINARY(*)
RUNES_HOST_BINARY(/)
#undef RUNES_HOST_BINARY
template <class T, std::size_t N> constexpr auto operator-(Vec<T, N> a) {
    return map_components(a, [](T x) { return -x; });
}
template <class T, std::size_t N> constexpr auto operator*(Vec<T, N> a, T b) {
    return map_components(a, [b](T x) { return x * b; });
}
template <class T, std::size_t N> constexpr auto operator*(T b, Vec<T, N> a) { return a * b; }
// Preserve Sowilo's historical scalar division order.
template <class T, std::size_t N> constexpr auto operator/(Vec<T, N> a, T b) {
    if constexpr (std::is_floating_point_v<T>)
        return a * (T(1) / b);
    else
        return map_components(a, [b](T x) { return x / b; });
}
template <std::size_t N> constexpr FloatVec<N> splat(float v) {
    FloatVec<N> r;
    for (auto &x : r.data) x = v;
    return r;
}
template <std::size_t N> constexpr auto scale(FloatVec<N> v, float s) { return v * s; }
namespace detail {
struct HostGeometry {
    template <std::size_t I, class V> static constexpr auto get(V v) { return v[I]; }
    template <class... T> static constexpr auto make(T... v) { return float3{v...}; }
};
} // namespace detail
template <std::size_t N> constexpr float dot(FloatVec<N> a, FloatVec<N> b) {
    return detail::dot<detail::HostGeometry>(a, b, std::make_index_sequence<N>{});
}
constexpr float3 cross(float3 a, float3 b) { return detail::cross<detail::HostGeometry>(a, b); }
template <std::size_t N> constexpr float length_squared(FloatVec<N> v) { return dot(v, v); }
template <std::size_t N> float length(FloatVec<N> v) { return std::sqrt(length_squared(v)); }
template <std::size_t N> auto normalize(FloatVec<N> v) { return v / length(v); }
// Select the bits of the original operand to preserve signed zero and NaN payloads.
constexpr float min(float a, float b) {
    return std::bit_cast<float>(b < a ? std::bit_cast<std::uint32_t>(b) : std::bit_cast<std::uint32_t>(a));
}
constexpr float max(float a, float b) {
    return std::bit_cast<float>(b > a ? std::bit_cast<std::uint32_t>(b) : std::bit_cast<std::uint32_t>(a));
}
constexpr float abs(float a) { return std::bit_cast<float>(std::bit_cast<std::uint32_t>(a) & 0x7fffffffu); }
template <std::size_t N> constexpr auto min(FloatVec<N> a, FloatVec<N> b) {
    return zip_components(a, b, [](float x, float y) { return runes::min(x, y); });
}
template <std::size_t N> constexpr auto max(FloatVec<N> a, FloatVec<N> b) {
    return zip_components(a, b, [](float x, float y) { return runes::max(x, y); });
}
template <std::size_t N> constexpr auto abs(FloatVec<N> a) {
    return map_components(a, [](float x) { return runes::abs(x); });
}
constexpr float clamp(float x, float lo, float hi) { return min(max(x, lo), hi); }
template <std::size_t N> constexpr auto clamp(FloatVec<N> x, FloatVec<N> lo, FloatVec<N> hi) {
    return min(max(x, lo), hi);
}

namespace detail {
template <class T> constexpr float point_lane(T v, std::size_t i) {
    if constexpr (is_vec_v<T>) return v[i];
    else return v;
}
template <class F, class... T>
constexpr auto map_float_lanes(F f, T... values) {
    using R = point_shape_t<T...>;
    if constexpr (is_vec_v<R>) {
        R result;
        for (std::size_t i = 0; i < is_vec<R>::size; ++i) result[i] = f(point_lane(values, i)...);
        return result;
    } else {
        return f(values...);
    }
}
} // namespace detail

template <typename A, typename B, typename T>
    requires detail::FloatPointOperands<A, B, T>
[[nodiscard]] constexpr auto lerp(A a, B b, T t) {
    return detail::map_float_lanes(detail::interpolate<float>, a, b, t);
}
template <typename T>
    requires detail::FloatPointOperands<T>
[[nodiscard]] constexpr auto saturate(T value) {
    return detail::map_float_lanes([](float x) { return runes::clamp(x, 0.f, 1.f); }, value);
}
template <typename E, typename X>
    requires detail::FloatPointOperands<E, X>
[[nodiscard]] constexpr auto step(E edge, X value) {
    return detail::map_float_lanes([](float e, float x) { return x < e ? 0.f : 1.f; }, edge, value);
}
template <typename A, typename B, typename X>
    requires detail::FloatPointOperands<A, B, X>
[[nodiscard]] constexpr auto smoothstep(A edge0, B edge1, X value) {
    return detail::map_float_lanes([](float a, float b, float x) {
        if (a == b) return runes::step(a, x);
        return detail::smooth_curve(runes::saturate((x - a) / (b - a)));
    }, edge0, edge1, value);
}
template <std::size_t N>
[[nodiscard]] constexpr FloatVec<N> reflect(FloatVec<N> incident, FloatVec<N> normal) {
    return incident - (2.f * runes::dot(normal, incident)) * normal;
}
template <std::size_t N>
[[nodiscard]] FloatVec<N> refract(FloatVec<N> incident, FloatVec<N> normal, float eta) {
    const float d = runes::dot(normal, incident);
    const float k = 1.f - eta * eta * (1.f - d * d);
    if (k < 0.f) return {};
    return eta * incident - (eta * d + std::sqrt(k)) * normal;
}
template <std::size_t N> [[nodiscard]] constexpr float min_component(FloatVec<N> v) {
    float result = v[N - 1];
    for (std::size_t i = N - 1; i > 0; --i) result = runes::min(v[i - 1], result);
    return result;
}
template <std::size_t N> [[nodiscard]] constexpr float max_component(FloatVec<N> v) {
    float result = v[N - 1];
    for (std::size_t i = N - 1; i > 0; --i) result = runes::max(v[i - 1], result);
    return result;
}
template <std::size_t N> auto normalize_safe(FloatVec<N> v, float minimum) {
    return v / std::sqrt(max(length_squared(v), minimum));
}
#define RUNES_HOST_UNARY(NAME)                                                                                         \
    inline float NAME(float x) { return std::NAME(x); }                                                                \
    template <std::size_t N> auto NAME(FloatVec<N> v) {                                                                \
        return map_components(v, [](float x) { return std::NAME(x); });                                                \
    }
RUNES_HOST_UNARY(sqrt)
RUNES_HOST_UNARY(sin)
RUNES_HOST_UNARY(cos)
RUNES_HOST_UNARY(floor)
RUNES_HOST_UNARY(acos)
RUNES_HOST_UNARY(exp)
RUNES_HOST_UNARY(exp2)
RUNES_HOST_UNARY(log2)
#undef RUNES_HOST_UNARY
inline float atan2(float y, float x) { return std::atan2(y, x); }
inline float pow(float x, float y) { return std::pow(x, y); }
inline float fma(float x, float y, float z) { return std::fma(x, y, z); }
template <std::size_t N> auto atan2(FloatVec<N> a, FloatVec<N> b) {
    return zip_components(a, b, [](float x, float y) { return std::atan2(x, y); });
}
template <std::size_t N> auto pow(FloatVec<N> a, FloatVec<N> b) {
    return zip_components(a, b, [](float x, float y) { return std::pow(x, y); });
}
template <std::size_t N> auto fma(FloatVec<N> a, FloatVec<N> b, FloatVec<N> c) {
    for (std::size_t i = 0; i < N; ++i) a[i] = std::fma(a[i], b[i], c[i]);
    return a;
}
inline bool isfinite(float x) { return std::isfinite(x); }
template <std::size_t N> BoolVec<N> isfinite(FloatVec<N> v) {
    BoolVec<N> r;
    for (std::size_t i = 0; i < N; ++i) r[i] = std::isfinite(v[i]);
    return r;
}
template <std::size_t N> constexpr FloatMatrix<N> identity_matrix() {
    FloatMatrix<N> r;
    for (std::size_t i = 0; i < N; ++i) r(i, i) = 1;
    return r;
}
template <std::size_t N> constexpr FloatMatrix<N> matrix_from_rows(const std::array<float, N * N> &a) {
    FloatMatrix<N> r;
    for (std::size_t i = 0; i < N * N; ++i) r(i / N, i % N) = a[i];
    return r;
}
template <std::size_t N> constexpr auto matrix_to_rows(const FloatMatrix<N> &m) {
    std::array<float, N * N> r;
    for (std::size_t i = 0; i < N * N; ++i) r[i] = m(i / N, i % N);
    return r;
}
template <std::size_t N> constexpr auto transpose(const FloatMatrix<N> &a) {
    FloatMatrix<N> r;
    for (std::size_t i = 0; i < N; ++i)
        for (std::size_t j = 0; j < N; ++j) r(i, j) = a(j, i);
    return r;
}
template <std::size_t N> constexpr auto operator+(const FloatMatrix<N> &a, const FloatMatrix<N> &b) {
    FloatMatrix<N> r;
    for (std::size_t i = 0; i < N; ++i) r.columns[i] = a.columns[i] + b.columns[i];
    return r;
}
template <std::size_t N> constexpr auto operator-(const FloatMatrix<N> &a, const FloatMatrix<N> &b) {
    FloatMatrix<N> r;
    for (std::size_t i = 0; i < N; ++i) r.columns[i] = a.columns[i] - b.columns[i];
    return r;
}
template <std::size_t N> constexpr auto operator*(const FloatMatrix<N> &a, const FloatMatrix<N> &b) {
    FloatMatrix<N> r;
    for (std::size_t i = 0; i < N; ++i)
        for (std::size_t j = 0; j < N; ++j)
            for (std::size_t k = 0; k < N; ++k) r(i, j) += a(i, k) * b(k, j);
    return r;
}
template <std::size_t N> constexpr auto operator*(const FloatMatrix<N> &a, FloatVec<N> b) {
    FloatVec<N> r;
    for (std::size_t i = 0; i < N; ++i)
        for (std::size_t k = 0; k < N; ++k) r[i] += a(i, k) * b[k];
    return r;
}
namespace detail {
struct HostFma {
    static float fma(float a, float b, float c) { return std::fma(a, b, c); }
};
} // namespace detail
template <std::size_t N> float determinant(const FloatMatrix<N> &matrix) {
    return detail::determinant<N, detail::HostFma>([&](unsigned row, unsigned column) { return matrix(row, column); });
}
} // namespace runes
