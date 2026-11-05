#pragma once
#include <cstddef>

namespace runes::math_detail {
// Host values and DSL snapshots use the same compensated arithmetic order.
template <class Ops, class T> auto difference_of_products(T a, T b, T c, T d) {
    const auto cd = c * d;
    return Ops::fma(a, b, -cd) + Ops::fma(-c, d, cd);
}
template <class T> struct Compensated {
    T value, error;
};
template <class Ops, class T, class... Rest> Compensated<T> inner_product(T a, T b, Rest... rest) {
    const auto product = a * b;
    const auto error = Ops::fma(a, b, -product);
    if constexpr (sizeof...(Rest) == 0)
        return {product, error};
    else {
        const auto tail = inner_product<Ops>(rest...);
        const auto sum = product + tail.value, delta = sum - product;
        const auto sum_error = (product - (sum - delta)) + (tail.value - delta);
        return {sum, error + tail.error + sum_error};
    }
}
template <std::size_t N, class Ops, class Element> auto determinant(Element m) {
    const auto minor = [&](unsigned r0, unsigned r1, unsigned c0, unsigned c1) {
        return difference_of_products<Ops>(m(r0, c0), m(r1, c1), m(r0, c1), m(r1, c0));
    };
    if constexpr (N == 2)
        return minor(0, 1, 0, 1);
    else if constexpr (N == 3) {
        const auto result =
            inner_product<Ops>(m(0, 0), minor(1, 2, 1, 2), -m(0, 1), minor(1, 2, 0, 2), m(0, 2), minor(1, 2, 0, 1));
        return result.value + result.error;
    } else {
        const auto result =
            inner_product<Ops>(minor(0, 1, 0, 1), minor(2, 3, 2, 3), -minor(0, 1, 0, 2), minor(2, 3, 1, 3),
                               minor(0, 1, 0, 3), minor(2, 3, 1, 2), minor(0, 1, 1, 2), minor(2, 3, 0, 3),
                               -minor(0, 1, 1, 3), minor(2, 3, 0, 2), minor(0, 1, 2, 3), minor(2, 3, 0, 1));
        return result.value + result.error;
    }
}
} // namespace runes::math_detail
