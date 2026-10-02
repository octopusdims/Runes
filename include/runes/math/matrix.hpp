#pragma once

#include <runes/math/functions.hpp>

namespace runes::dsl {
namespace detail {

// Compensate a*b-c*d before cancellation discards the product's rounding error.
// https://pharr.org/matt/blog/2019/11/03/difference-of-floats
[[nodiscard]] inline auto difference_of_products(Value<float> a, Value<float> b,
                                                 Value<float> c, Value<float> d) {
    const auto cd = c * d;
    return dsl::fma(a, b, -cd) + dsl::fma(-c, d, cd);
}

struct CompensatedFloat { Value<float> value, error; };

template<typename... Rest>
[[nodiscard]] CompensatedFloat inner_product(Value<float> a, Value<float> b, Rest... rest) {
    const auto product = a * b;
    const auto error = dsl::fma(a, b, -product);
    if constexpr (sizeof...(Rest) == 0) {
        return {product, error};
    } else {
        const auto tail = inner_product(rest...);
        // TwoSum retains the rounding error when adding the leading products.
        const auto sum = product + tail.value, delta = sum - product;
        const auto sum_error = (product - (sum - delta)) + (tail.value - delta);
        return {sum, error + tail.error + sum_error};
    }
}

} // namespace detail

template<typename X>
    requires detail::is_value_v<X> && is_float_matrix_v<detail::dsl_value_type_t<X>>
[[nodiscard]] auto determinant(X &&value) {
    using T = detail::dsl_value_type_t<X>;
    constexpr auto n = is_float_matrix<T>::size;
    const auto matrix = detail::as_value<T>(std::forward<X>(value));
    const auto columns = [&]<std::size_t... I>(std::index_sequence<I...>) {
        return std::array{extract<I>(matrix)...};
    }(std::make_index_sequence<n>{});
    const auto m = [&](unsigned row, unsigned column) {
        auto &builder = matrix.builder();
        return detail::materialize<float>(builder,
            builder.extract(columns[column].node(), row, ir::type_of<float>()));
    };
    const auto minor = [&](unsigned r0, unsigned r1, unsigned c0, unsigned c1) {
        return detail::difference_of_products(m(r0, c0), m(r1, c1), m(r0, c1), m(r1, c0));
    };
    if constexpr (n == 2) {
        return minor(0, 1, 0, 1);
    } else if constexpr (n == 3) {
        const auto result = detail::inner_product(
            m(0, 0), minor(1, 2, 1, 2), -m(0, 1), minor(1, 2, 0, 2),
            m(0, 2), minor(1, 2, 0, 1));
        return result.value + result.error;
    } else {
        // Laplace expansion by the first two rows shares the 2x2 minors.
        const auto result = detail::inner_product(
            minor(0, 1, 0, 1), minor(2, 3, 2, 3), -minor(0, 1, 0, 2), minor(2, 3, 1, 3),
            minor(0, 1, 0, 3), minor(2, 3, 1, 2), minor(0, 1, 1, 2), minor(2, 3, 0, 3),
            -minor(0, 1, 1, 3), minor(2, 3, 0, 2), minor(0, 1, 2, 3), minor(2, 3, 0, 1));
        return result.value + result.error;
    }
}

} // namespace runes::dsl
