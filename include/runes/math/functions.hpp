#pragma once

#include <runes/dsl/stmt.hpp>

namespace runes::dsl {

namespace detail {

template<typename T>
concept FloatMathValue = is_dsl_value_v<T> &&
    (ir::type_of<dsl_value_type_t<T>>().scalar == ir::ScalarKind::f32) &&
    !ir::type_of<dsl_value_type_t<T>>().is_matrix();

template<typename X, typename T>
inline constexpr bool math_operand_matches = [] {
    if constexpr (is_dsl_value_v<X>) return std::same_as<dsl_value_type_t<X>, T>;
    else return std::convertible_to<X, T>;
}();
template<typename L, typename R>
concept FloatMathOperands = BinaryOperands<L, R> && FloatMathValue<Var<binary_value_t<L, R>>> &&
    math_operand_matches<L, binary_value_t<L, R>> && math_operand_matches<R, binary_value_t<L, R>>;

template<typename... Args> struct math_argument_type { using type = void; };
template<typename First, typename... Rest>
struct math_argument_type<First, Rest...> : std::conditional_t<is_dsl_value_v<First>,
    dsl_value_type<std::remove_cvref_t<First>>, math_argument_type<Rest...>> {};
template<typename... Args> using math_argument_t = typename math_argument_type<Args...>::type;
template<typename... Args>
concept FloatMathArguments = (is_dsl_value_v<Args> || ...) &&
    FloatMathValue<Var<math_argument_t<Args...>>> &&
    (math_operand_matches<Args, math_argument_t<Args...>> && ...);

template<typename T> struct bool_shape { using type = bool; };
template<std::size_t N> struct bool_shape<Vec<float, N>> { using type = Vec<bool, N>; };

template<ir::IntrinsicOp Op, FloatMathValue X>
[[nodiscard]] auto math_unary(X &&value, const std::source_location &where) {
    using T = dsl_value_type_t<X>;
    using R = std::conditional_t<Op == ir::IntrinsicOp::isfinite, typename bool_shape<T>::type, T>;
    auto x = as_expr<T>(std::forward<X>(value));
    const auto location = SourceLocation::current(where);
    auto &builder = x.builder();
    return materialize<R>(builder, builder.intrinsic(Op,
        {x.node(), ir::invalid_node, ir::invalid_node, ir::invalid_node},
        ir::type_of<R>(), location), location);
}

template<ir::IntrinsicOp Op, typename Y, typename X> requires FloatMathOperands<Y, X>
[[nodiscard]] auto math_binary(Y &&y, X &&x, const std::source_location &where) {
    using T = detail::binary_value_t<Y, X>;
    auto a = detail::as_expr<T>(std::forward<Y>(y));
    auto b = detail::as_expr<T>(std::forward<X>(x));
    auto &builder = a.builder();
    if (&builder != &b.builder()) {
        throw detail::BuildFailure{Error{.code = ErrorCode::invalid_program,
                                         .message = "math operands belong to different kernels",
                                         .location = SourceLocation::current(where)}};
    }
    const auto location = SourceLocation::current(where);
    return detail::materialize<T>(builder, builder.intrinsic(Op,
        {a.node(), b.node(), ir::invalid_node, ir::invalid_node}, ir::type_of<T>(), location), location);
}

} // namespace detail

// Device math produces ordinary value snapshots; it never invokes host math.
template<detail::FloatMathValue X>
[[nodiscard]] auto sqrt(X &&x, const std::source_location &where = std::source_location::current()) {
    return detail::math_unary<ir::IntrinsicOp::sqrt>(std::forward<X>(x), where);
}
template<detail::FloatMathValue X>
[[nodiscard]] auto sin(X &&x, const std::source_location &where = std::source_location::current()) {
    return detail::math_unary<ir::IntrinsicOp::sin>(std::forward<X>(x), where);
}
template<detail::FloatMathValue X>
[[nodiscard]] auto cos(X &&x, const std::source_location &where = std::source_location::current()) {
    return detail::math_unary<ir::IntrinsicOp::cos>(std::forward<X>(x), where);
}
template<detail::FloatMathValue X>
[[nodiscard]] auto floor(X &&x, const std::source_location &where = std::source_location::current()) {
    return detail::math_unary<ir::IntrinsicOp::floor>(std::forward<X>(x), where);
}
template<detail::FloatMathValue X>
[[nodiscard]] auto acos(X &&x, const std::source_location &where = std::source_location::current()) {
    return detail::math_unary<ir::IntrinsicOp::acos>(std::forward<X>(x), where);
}
template<detail::FloatMathValue X>
[[nodiscard]] auto exp(X &&x, const std::source_location &where = std::source_location::current()) {
    return detail::math_unary<ir::IntrinsicOp::exp>(std::forward<X>(x), where);
}
template<DslPrimitive T> requires detail::FloatMathValue<Var<T>>
[[nodiscard]] auto isfinite(const Var<T> &x,
                            const std::source_location &where = std::source_location::current()) {
    return detail::math_unary<ir::IntrinsicOp::isfinite>(x, where);
}
template<DslPrimitive T> requires detail::FloatMathValue<Expr<T>>
[[nodiscard]] auto isfinite(const Expr<T> &x,
                            const std::source_location &where = std::source_location::current()) {
    return detail::math_unary<ir::IntrinsicOp::isfinite>(x, where);
}

template<typename Y, typename X> requires detail::FloatMathOperands<Y, X>
[[nodiscard]] auto atan2(Y &&y, X &&x,
                         const std::source_location &where = std::source_location::current()) {
    return detail::math_binary<ir::IntrinsicOp::atan2>(std::forward<Y>(y), std::forward<X>(x), where);
}
template<typename X, typename Y> requires detail::FloatMathOperands<X, Y>
[[nodiscard]] auto pow(X &&x, Y &&y,
                       const std::source_location &where = std::source_location::current()) {
    return detail::math_binary<ir::IntrinsicOp::pow>(std::forward<X>(x), std::forward<Y>(y), where);
}
template<detail::FloatMathValue X>
[[nodiscard]] auto exp2(X &&x, const std::source_location &where = std::source_location::current()) {
    return detail::math_unary<ir::IntrinsicOp::exp2>(std::forward<X>(x), where);
}
template<detail::FloatMathValue X>
[[nodiscard]] auto log2(X &&x, const std::source_location &where = std::source_location::current()) {
    return detail::math_unary<ir::IntrinsicOp::log2>(std::forward<X>(x), where);
}

template<typename A, typename B, typename C> requires detail::FloatMathArguments<A, B, C>
[[nodiscard]] auto fma(A &&a, B &&b, C &&c,
                       const std::source_location &where = std::source_location::current()) {
    using T = detail::math_argument_t<A, B, C>;
    const std::array operands{detail::as_expr<T>(std::forward<A>(a)),
                             detail::as_expr<T>(std::forward<B>(b)),
                             detail::as_expr<T>(std::forward<C>(c))};
    auto &builder = operands[0].builder();
    const auto location = SourceLocation::current(where);
    for (const auto &operand : operands) {
        if (&builder != &operand.builder()) {
            throw detail::BuildFailure{Error{.code = ErrorCode::invalid_program,
                .message = "math operands belong to different kernels", .location = location}};
        }
    }
    return detail::materialize<T>(builder, builder.intrinsic(ir::IntrinsicOp::fma,
        {operands[0].node(), operands[1].node(), operands[2].node(), ir::invalid_node},
        ir::type_of<T>(), location), location);
}

namespace detail {
template<typename T, typename Operation>
[[nodiscard]] auto math_components(Expr<T> value, Operation operation) {
    if constexpr (is_vec_v<T>) {
        return [&]<std::size_t... I>(std::index_sequence<I...>) {
            return make_vector<float, sizeof...(I)>(operation(extract<I>(value))...);
        }(std::make_index_sequence<is_vec<T>::size>{});
    } else return operation(value);
}
template<bool Maximum, typename T>
[[nodiscard]] auto ordered_extreme(Expr<T> a, Expr<T> b) {
    if constexpr (is_vec_v<T>) {
        return [&]<std::size_t... I>(std::index_sequence<I...>) {
            return make_vector<float, sizeof...(I)>(
                ordered_extreme<Maximum, float>(extract<I>(a), extract<I>(b))...);
        }(std::make_index_sequence<is_vec<T>::size>{});
    } else {
        // Guard unordered inputs and zero ties in integer space. Vulkan's
        // default float mode may otherwise fold this into fmin/fmax semantics.
        const auto a_bits = bitcast<std::uint32_t>(a);
        const auto b_bits = bitcast<std::uint32_t>(b);
        const auto a_magnitude = a_bits & 0x7fffffffu;
        const auto b_magnitude = b_bits & 0x7fffffffu;
        Var<std::uint32_t> result = a_bits;
        if_((a_magnitude <= 0x7f800000u) & (b_magnitude <= 0x7f800000u) &
            ((a_magnitude | b_magnitude) != 0u), [&] {
            if constexpr (Maximum) if_(b > a, [&] { result = b_bits; });
            else if_(b < a, [&] { result = b_bits; });
        });
        return bitcast<float>(result);
    }
}
} // namespace detail

// Ordered comparisons retain the first operand on ties or unordered inputs.
template<typename L, typename R> requires detail::FloatMathOperands<L, R>
[[nodiscard]] auto min(L &&lhs, R &&rhs) {
    using T = detail::binary_value_t<L, R>;
    return detail::ordered_extreme<false>(detail::as_expr<T>(std::forward<L>(lhs)),
                                         detail::as_expr<T>(std::forward<R>(rhs)));
}
template<typename L, typename R> requires detail::FloatMathOperands<L, R>
[[nodiscard]] auto max(L &&lhs, R &&rhs) {
    using T = detail::binary_value_t<L, R>;
    return detail::ordered_extreme<true>(detail::as_expr<T>(std::forward<L>(lhs)),
                                        detail::as_expr<T>(std::forward<R>(rhs)));
}
template<detail::FloatMathValue X>
[[nodiscard]] auto abs(X &&value) {
    using T = detail::dsl_value_type_t<X>;
    return detail::math_components(detail::as_expr<T>(std::forward<X>(value)), [](auto x) {
        return bitcast<float>(bitcast<std::uint32_t>(x) & 0x7fffffffu);
    });
}
template<detail::FloatMathValue X, typename L, typename H>
    requires detail::math_operand_matches<L, detail::dsl_value_type_t<X>> &&
             detail::math_operand_matches<H, detail::dsl_value_type_t<X>>
[[nodiscard]] auto clamp(X &&value, L &&low, H &&high) {
    return dsl::min(dsl::max(std::forward<X>(value), std::forward<L>(low)), std::forward<H>(high));
}
template<std::size_t N, detail::FloatMathValue X>
    requires (N >= 2 && N <= 4 && std::same_as<detail::dsl_value_type_t<X>, float>)
[[nodiscard]] auto splat(X &&value) {
    auto x = detail::as_expr<float>(std::forward<X>(value));
    return [&]<std::size_t... I>(std::index_sequence<I...>) {
        return detail::make_vector<float, N>((static_cast<void>(I), x)...);
    }(std::make_index_sequence<N>{});
}
template<detail::FloatMathValue X, typename S>
    requires is_vec_v<detail::dsl_value_type_t<X>> && detail::math_operand_matches<S, float>
[[nodiscard]] auto scale(X &&value, S &&factor) {
    using T = detail::dsl_value_type_t<X>;
    return detail::as_expr<T>(std::forward<X>(value)) *
        dsl::splat<is_vec<T>::size>(detail::as_expr<float>(std::forward<S>(factor)));
}
template<typename L, typename R>
    requires detail::FloatMathOperands<L, R> && is_vec_v<detail::binary_value_t<L, R>>
[[nodiscard]] auto dot(L &&lhs, R &&rhs) {
    using T = detail::binary_value_t<L, R>;
    auto a = detail::as_expr<T>(std::forward<L>(lhs));
    auto b = detail::as_expr<T>(std::forward<R>(rhs));
    return [&]<std::size_t... I>(std::index_sequence<I...>) {
        return (... + (extract<I>(a) * extract<I>(b)));
    }(std::make_index_sequence<is_vec<T>::size>{});
}
template<typename L, typename R>
    requires detail::FloatMathOperands<L, R> && std::same_as<detail::binary_value_t<L, R>, float3>
[[nodiscard]] auto cross(L &&lhs, R &&rhs) {
    auto a = detail::as_expr<float3>(std::forward<L>(lhs));
    auto b = detail::as_expr<float3>(std::forward<R>(rhs));
    return make_float3(extract<1>(a) * extract<2>(b) - extract<2>(a) * extract<1>(b),
                       extract<2>(a) * extract<0>(b) - extract<0>(a) * extract<2>(b),
                       extract<0>(a) * extract<1>(b) - extract<1>(a) * extract<0>(b));
}

} // namespace runes::dsl
