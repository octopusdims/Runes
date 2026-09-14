#pragma once

#include <runes/dsl/stmt.hpp>

namespace runes::dsl {

namespace detail {

template<typename T>
concept FloatMathValue = is_dsl_value_v<T> &&
    (ir::type_of<dsl_value_type_t<T>>().scalar == ir::ScalarKind::f32) &&
    !ir::type_of<dsl_value_type_t<T>>().is_matrix();

template<typename T> struct bool_shape { using type = bool; };
template<std::size_t N> struct bool_shape<Vec<float, N>> { using type = Vec<bool, N>; };

template<ir::IntrinsicOp Op, FloatMathValue X>
[[nodiscard]] auto math_unary(X &&value, const std::source_location &where) {
    using T = dsl_value_type_t<X>;
    using R = std::conditional_t<Op == ir::IntrinsicOp::isfinite, typename bool_shape<T>::type, T>;
    auto x = as_expr<T>(std::forward<X>(value));
    const auto location = SourceLocation::current(where);
    auto &builder = x.builder();
    return materialize<R>(builder, builder.intrinsic(Op, x.node(), ir::invalid_node,
                                                     ir::type_of<R>(), location), location);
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

template<typename Y, typename X>
    requires detail::BinaryOperands<Y, X> &&
             (ir::type_of<detail::binary_value_t<Y, X>>().scalar == ir::ScalarKind::f32) &&
             (!ir::type_of<detail::binary_value_t<Y, X>>().is_matrix())
[[nodiscard]] auto atan2(Y &&y, X &&x,
                         const std::source_location &where = std::source_location::current()) {
    using T = detail::binary_value_t<Y, X>;
    auto a = detail::as_expr<T>(std::forward<Y>(y));
    auto b = detail::as_expr<T>(std::forward<X>(x));
    auto &builder = a.builder();
    if (&builder != &b.builder()) {
        throw detail::BuildFailure{Error{.code = ErrorCode::invalid_program,
                                         .message = "atan2 operands belong to different kernels",
                                         .location = SourceLocation::current(where)}};
    }
    const auto location = SourceLocation::current(where);
    return detail::materialize<T>(builder, builder.intrinsic(ir::IntrinsicOp::atan2,
        a.node(), b.node(), ir::type_of<T>(), location), location);
}

} // namespace runes::dsl
