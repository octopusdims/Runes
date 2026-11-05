#pragma once

#include <array>
#include <runes/dsl/operators.hpp>

namespace runes::dsl {
namespace detail {
template <std::size_t I, typename T, std::size_t N>
Value<T> horner_expression(const Value<T> &x, const std::array<T, N> &coefficients) {
    if constexpr (I + 1 == N) {
        return literal_value<T>(coefficients[I]);
    } else {
        auto tail = horner_expression<I + 1>(x, coefficients);
        auto coefficient = literal_value<T>(coefficients[I]);
        auto &builder = x.builder();
        auto product = builder.binary(runes::BinaryOp::multiply, x.node(), tail.node(), runes::type_of<T>());
        return adopt_value<T>(builder,
                              builder.binary(runes::BinaryOp::add, coefficient.node(), product, runes::type_of<T>()));
    }
}
} // namespace detail

// Coefficients are host constants in ascending power order. The result is a
// single value snapshot; intermediate Horner stages need no device locals.
template <typename X, typename T, std::size_t N>
    requires(N > 0 && std::floating_point<T> && detail::is_dsl_value_v<X> &&
             std::same_as<detail::dsl_value_type_t<X>, T>)
[[nodiscard]] Value<T> horner(const X &x, const std::array<T, N> &coefficients) {
    auto expression = detail::horner_expression<0>(detail::as_value<T>(x), coefficients);
    return detail::materialize<T>(expression.builder(), expression.node());
}
} // namespace runes::dsl
