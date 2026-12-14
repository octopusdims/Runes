#pragma once
#include <cstddef>
#include <utility>
#include <runes/math/types.hpp>

namespace runes::detail {
// Scalar operands broadcast to a common floating-point vector width.
template <class... T> struct point_shape {
    using type = float;
};
template <class First, class... Rest>
struct point_shape<First, Rest...>
    : std::conditional_t<is_vec_v<First>, std::type_identity<First>, point_shape<Rest...>> {};
template <class... T> using point_shape_t = typename point_shape<T...>::type;
template <class T>
concept FloatVector = is_vec_v<T> && std::same_as<typename is_vec<T>::scalar_type, float>;
template <class... T>
concept FloatPointOperands =
    ((std::same_as<T, float> || (FloatVector<T> && std::same_as<T, point_shape_t<T...>>)) && ...);

template <class T> constexpr auto interpolate(T a, T b, T t) { return a + (b - a) * t; }
template <class T> constexpr auto smooth_curve(T t) { return t * t * (3.f - 2.f * t); }

// Operations are supplied by the immediate-value or recording adapter. Keep
// evaluation order identical in both paths (in particular, do not add FMA).
template <class Ops, class V, std::size_t... I> constexpr auto dot(V a, V b, std::index_sequence<I...>) {
    return (... + (Ops::template get<I>(a) * Ops::template get<I>(b)));
}
template <class Ops, class V> constexpr auto cross(V a, V b) {
    return Ops::make(
        Ops::template get<1>(a) * Ops::template get<2>(b) - Ops::template get<2>(a) * Ops::template get<1>(b),
        Ops::template get<2>(a) * Ops::template get<0>(b) - Ops::template get<0>(a) * Ops::template get<2>(b),
        Ops::template get<0>(a) * Ops::template get<1>(b) - Ops::template get<1>(a) * Ops::template get<0>(b));
}
} // namespace runes::detail
