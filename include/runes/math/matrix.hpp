#pragma once

#include <runes/math/functions.hpp>
#include <runes/math/detail/determinant.hpp>

namespace runes::dsl {
namespace detail {
struct DslFma {
    static auto fma(Value<float> a, Value<float> b, Value<float> c) { return dsl::fma(a, b, c); }
};
} // namespace detail

template <typename X>
    requires detail::is_dsl_value_v<X> && is_float_matrix_v<detail::dsl_value_type_t<X>>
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
                                          builder.extract(columns[column].node(), row, runes::type_of<float>()));
    };
    return runes::math_detail::determinant<n, detail::DslFma>(m);
}

template <std::size_t N> [[nodiscard]] Value<FloatMatrix<N>> transpose(Value<FloatMatrix<N>> m) {
    const auto column = [&]<std::size_t C>() {
        return [&]<std::size_t... I>(std::index_sequence<I...>) {
            return detail::make_vector<float, N>(extract<C>(extract<I>(m))...);
        }(std::make_index_sequence<N>{});
    };
    if constexpr (N == 2)
        return make_float2x2(column.template operator()<0>(), column.template operator()<1>());
    else if constexpr (N == 3)
        return make_float3x3(column.template operator()<0>(), column.template operator()<1>(),
                             column.template operator()<2>());
    else
        return make_float4x4(column.template operator()<0>(), column.template operator()<1>(),
                             column.template operator()<2>(), column.template operator()<3>());
}

template <std::size_t N> [[nodiscard]] Value<FloatMatrix<N>> transpose(const Var<FloatMatrix<N>> &matrix) {
    return transpose(matrix.load());
}

} // namespace runes::dsl
