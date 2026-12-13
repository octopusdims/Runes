#pragma once

#include <runes/dsl/stmt.hpp>
#include <runes/math/geometry.hpp>

namespace runes::dsl {

namespace detail {

template <typename T>
concept FloatMathValue =
    is_dsl_value_v<T> && (runes::type_of<dsl_value_type_t<T>>().scalar == runes::ScalarKind::f32) &&
    !runes::type_of<dsl_value_type_t<T>>().is_matrix();

template <typename X, typename T>
inline constexpr bool math_operand_matches = [] {
    if constexpr (is_dsl_value_v<X>)
        return std::same_as<dsl_value_type_t<X>, T>;
    else
        return std::convertible_to<X, T>;
}();
template <typename L, typename R>
concept FloatMathOperands =
    BinaryOperands<L, R> && FloatMathValue<Value<binary_value_t<L, R>>> &&
    math_operand_matches<L, binary_value_t<L, R>> && math_operand_matches<R, binary_value_t<L, R>>;

template <typename L, typename R>
concept FloatBoundOperands =
    FloatMathOperands<L, R> || (ArithmeticOperands<L, R> && (ScalarForVector<L, R> || ScalarForVector<R, L>) &&
                                FloatMathValue<Value<arithmetic_type_t<L, R>>>);

template <typename... Args> struct math_argument_type {
    using type = void;
};
template <typename First, typename... Rest>
struct math_argument_type<First, Rest...>
    : std::conditional_t<is_dsl_value_v<First>, dsl_value_type<std::remove_cvref_t<First>>,
                         math_argument_type<Rest...>> {};
template <typename... Args> using math_argument_t = typename math_argument_type<Args...>::type;
template <typename... Args>
concept FloatMathArguments = (is_dsl_value_v<Args> || ...) && FloatMathValue<Value<math_argument_t<Args...>>> &&
                             (math_operand_matches<Args, math_argument_t<Args...>> && ...);

template <typename T> struct bool_shape {
    using type = bool;
};
template <std::size_t N> struct bool_shape<Vec<float, N>> {
    using type = Vec<bool, N>;
};

template <runes::IntrinsicOp Op, FloatMathValue X>
[[nodiscard]] auto math_unary(X &&value, const std::source_location &where) {
    using T = dsl_value_type_t<X>;
    using R = std::conditional_t<Op == runes::IntrinsicOp::isfinite, typename bool_shape<T>::type, T>;
    auto x = as_value<T>(std::forward<X>(value));
    const auto location = SourceLocation::current(where);
    auto &builder = x.builder();
    return materialize<R>(builder,
                          builder.intrinsic(Op, {x.node(), ast::invalid_expr, ast::invalid_expr, ast::invalid_expr},
                                            runes::type_of<R>(), location),
                          location);
}

template <runes::IntrinsicOp Op, typename Y, typename X>
    requires FloatBoundOperands<Y, X>
[[nodiscard]] auto math_binary(Y &&y, X &&x, const std::source_location &where) {
    using T = arithmetic_type_t<Y, X>;
    auto a = arithmetic_operand<T>(std::forward<Y>(y));
    auto b = arithmetic_operand<T>(std::forward<X>(x));
    auto &builder = a.builder();
    const auto location = SourceLocation::current(where);
    return detail::materialize<T>(builder,
                                  builder.intrinsic(Op, {a.node(), b.node(), ast::invalid_expr, ast::invalid_expr},
                                                    runes::type_of<T>(), location),
                                  location);
}

} // namespace detail

// Device math produces ordinary value snapshots; it never invokes host math.
template <detail::FloatMathValue X>
[[nodiscard]] auto sqrt(X &&x, const std::source_location &where = std::source_location::current()) {
    return detail::math_unary<runes::IntrinsicOp::sqrt>(std::forward<X>(x), where);
}
template <detail::FloatMathValue X>
[[nodiscard]] auto sin(X &&x, const std::source_location &where = std::source_location::current()) {
    return detail::math_unary<runes::IntrinsicOp::sin>(std::forward<X>(x), where);
}
template <detail::FloatMathValue X>
[[nodiscard]] auto cos(X &&x, const std::source_location &where = std::source_location::current()) {
    return detail::math_unary<runes::IntrinsicOp::cos>(std::forward<X>(x), where);
}
template <detail::FloatMathValue X>
[[nodiscard]] auto floor(X &&x, const std::source_location &where = std::source_location::current()) {
    return detail::math_unary<runes::IntrinsicOp::floor>(std::forward<X>(x), where);
}
template <detail::FloatMathValue X>
[[nodiscard]] auto acos(X &&x, const std::source_location &where = std::source_location::current()) {
    return detail::math_unary<runes::IntrinsicOp::acos>(std::forward<X>(x), where);
}
template <detail::FloatMathValue X>
[[nodiscard]] auto exp(X &&x, const std::source_location &where = std::source_location::current()) {
    return detail::math_unary<runes::IntrinsicOp::exp>(std::forward<X>(x), where);
}
template <DslPrimitive T>
    requires detail::FloatMathValue<Value<T>>
[[nodiscard]] auto isfinite(const Value<T> &x, const std::source_location &where = std::source_location::current()) {
    return detail::math_unary<runes::IntrinsicOp::isfinite>(x, where);
}

template <DslPrimitive T>
    requires detail::FloatMathValue<Value<T>>
[[nodiscard]] auto isfinite(const Var<T> &x, const std::source_location &where = std::source_location::current()) {
    return detail::math_unary<runes::IntrinsicOp::isfinite>(x, where);
}

template <typename Y, typename X>
    requires detail::FloatMathOperands<Y, X>
[[nodiscard]] auto atan2(Y &&y, X &&x, const std::source_location &where = std::source_location::current()) {
    return detail::math_binary<runes::IntrinsicOp::atan2>(std::forward<Y>(y), std::forward<X>(x), where);
}
template <typename X, typename Y>
    requires detail::FloatMathOperands<X, Y>
[[nodiscard]] auto pow(X &&x, Y &&y, const std::source_location &where = std::source_location::current()) {
    return detail::math_binary<runes::IntrinsicOp::pow>(std::forward<X>(x), std::forward<Y>(y), where);
}
template <detail::FloatMathValue X>
[[nodiscard]] auto exp2(X &&x, const std::source_location &where = std::source_location::current()) {
    return detail::math_unary<runes::IntrinsicOp::exp2>(std::forward<X>(x), where);
}
template <detail::FloatMathValue X>
[[nodiscard]] auto log2(X &&x, const std::source_location &where = std::source_location::current()) {
    return detail::math_unary<runes::IntrinsicOp::log2>(std::forward<X>(x), where);
}

template <typename A, typename B, typename C>
    requires detail::FloatMathArguments<A, B, C>
[[nodiscard]] auto fma(A &&a, B &&b, C &&c, const std::source_location &where = std::source_location::current()) {
    using T = detail::math_argument_t<A, B, C>;
    const std::array operands{detail::as_value<T>(std::forward<A>(a)), detail::as_value<T>(std::forward<B>(b)),
                              detail::as_value<T>(std::forward<C>(c))};
    auto &builder = operands[0].builder();
    const auto location = SourceLocation::current(where);
    return detail::materialize<T>(
        builder,
        builder.intrinsic(runes::IntrinsicOp::fma,
                          {operands[0].node(), operands[1].node(), operands[2].node(), ast::invalid_expr},
                          runes::type_of<T>(), location),
        location);
}

// Semantic operations preserve first-operand ties/NaNs and the sign-bit abs contract.
template <typename L, typename R>
    requires detail::FloatBoundOperands<L, R>
[[nodiscard]] auto min(L &&lhs, R &&rhs, const std::source_location &where = std::source_location::current()) {
    return detail::math_binary<runes::IntrinsicOp::ordered_min>(std::forward<L>(lhs), std::forward<R>(rhs), where);
}
template <typename L, typename R>
    requires detail::FloatBoundOperands<L, R>
[[nodiscard]] auto max(L &&lhs, R &&rhs, const std::source_location &where = std::source_location::current()) {
    return detail::math_binary<runes::IntrinsicOp::ordered_max>(std::forward<L>(lhs), std::forward<R>(rhs), where);
}
template <detail::FloatMathValue X>
[[nodiscard]] auto abs(X &&value, const std::source_location &where = std::source_location::current()) {
    return detail::math_unary<runes::IntrinsicOp::abs>(std::forward<X>(value), where);
}

template <detail::FloatMathValue X, typename L, typename H>
    requires(detail::math_operand_matches<L, detail::dsl_value_type_t<X>> || detail::ScalarForVector<L, X>) &&
            (detail::math_operand_matches<H, detail::dsl_value_type_t<X>> || detail::ScalarForVector<H, X>)
[[nodiscard]] auto clamp(X &&value, L &&low, H &&high) {
    return dsl::min(dsl::max(std::forward<X>(value), std::forward<L>(low)), std::forward<H>(high));
}
template <std::size_t N, detail::FloatMathValue X>
    requires(N >= 2 && N <= 4 && std::same_as<detail::dsl_value_type_t<X>, float>)
[[nodiscard]] auto splat(X &&value) {
    auto x = detail::as_value<float>(std::forward<X>(value));
    return [&]<std::size_t... I>(std::index_sequence<I...>) {
        return detail::make_vector<float, N>((static_cast<void>(I), x)...);
    }(std::make_index_sequence<N>{});
}
template <detail::FloatMathValue X, typename S>
    requires is_vec_v<detail::dsl_value_type_t<X>> && detail::math_operand_matches<S, float>
[[nodiscard]] auto scale(X &&value, S &&factor) {
    using T = detail::dsl_value_type_t<X>;
    return detail::as_value<T>(std::forward<X>(value)) *
           dsl::splat<is_vec<T>::size>(detail::as_value<float>(std::forward<S>(factor)));
}
namespace detail {
struct GeometryOps {
    template <std::size_t I, class V> static auto get(V v) { return dsl::extract<I>(v); }
    template <class... T> static auto make(T... v) { return dsl::make_float3(v...); }
};
} // namespace detail

template <typename L, typename R>
    requires detail::FloatMathOperands<L, R> && is_vec_v<detail::binary_value_t<L, R>>
[[nodiscard]] auto dot(L &&lhs, R &&rhs) {
    using T = detail::binary_value_t<L, R>;
    auto a = detail::as_value<T>(std::forward<L>(lhs));
    auto b = detail::as_value<T>(std::forward<R>(rhs));
    return runes::detail::dot<detail::GeometryOps>(a, b, std::make_index_sequence<is_vec<T>::size>{});
}
template <typename L, typename R>
    requires detail::FloatMathOperands<L, R> && std::same_as<detail::binary_value_t<L, R>, float3>
[[nodiscard]] auto cross(L &&lhs, R &&rhs) {
    auto a = detail::as_value<float3>(std::forward<L>(lhs));
    auto b = detail::as_value<float3>(std::forward<R>(rhs));
    return runes::detail::cross<detail::GeometryOps>(a, b);
}

template <detail::FloatMathValue X>
    requires is_vec_v<detail::dsl_value_type_t<X>>
[[nodiscard]] auto length_squared(X &&value) {
    const auto x = detail::as_value<detail::dsl_value_type_t<X>>(std::forward<X>(value));
    return dsl::dot(x, x);
}
template <detail::FloatMathValue X>
    requires is_vec_v<detail::dsl_value_type_t<X>>
[[nodiscard]] auto length(X &&value) {
    const auto x = detail::as_value<detail::dsl_value_type_t<X>>(std::forward<X>(value));
    return dsl::sqrt(dsl::length_squared(x));
}
template <detail::FloatMathValue X>
    requires is_vec_v<detail::dsl_value_type_t<X>>
[[nodiscard]] auto normalize(X &&value) {
    const auto x = detail::as_value<detail::dsl_value_type_t<X>>(std::forward<X>(value));
    return dsl::scale(x, 1.f / dsl::length(x));
}
template <detail::FloatMathValue X, class S>
    requires is_vec_v<detail::dsl_value_type_t<X>>
[[nodiscard]] auto normalize_safe(X &&value, S &&minimum) {
    const auto x = detail::as_value<detail::dsl_value_type_t<X>>(std::forward<X>(value));
    return dsl::scale(x, 1.f / dsl::sqrt(dsl::max(dsl::length_squared(x), std::forward<S>(minimum))));
}

} // namespace runes::dsl
