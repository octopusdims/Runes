#pragma once

#include <runes/dsl/stmt.hpp>

namespace runes::dsl {

namespace detail {

// Integer classification and stepping also preserve subnormal and NaN bit patterns.
template<bool Up>
[[nodiscard]] inline UInt adjacent_float_bits(const Expr<std::uint32_t> &bits) {
    UInt result = bits;
    const auto magnitude = bits & 0x7fffffffu;
    if_((magnitude <= 0x7f800000u) & (bits != (Up ? 0x7f800000u : 0xff800000u)), [&] {
        if_else(magnitude == 0u, [&] { result = Up ? 1u : 0x80000001u; }, [&] {
            const auto negative = (bits & 0x80000000u) != 0u;
            if_else(negative, [&] { result = Up ? bits - 1u : bits + 1u; },
                             [&] { result = Up ? bits + 1u : bits - 1u; });
        });
    });
    return result;
}

} // namespace detail

template<typename X>
    requires detail::is_dsl_value_v<X> && std::same_as<detail::dsl_value_type_t<X>, float>
[[nodiscard]] Float next_float_up(X &&x,
                                  const std::source_location &where = std::source_location::current()) {
    const auto bits = bitcast<std::uint32_t>(std::forward<X>(x), where);
    return bitcast<float>(detail::adjacent_float_bits<true>(bits), where);
}

template<typename X>
    requires detail::is_dsl_value_v<X> && std::same_as<detail::dsl_value_type_t<X>, float>
[[nodiscard]] Float next_float_down(X &&x,
                                    const std::source_location &where = std::source_location::current()) {
    const auto bits = bitcast<std::uint32_t>(std::forward<X>(x), where);
    return bitcast<float>(detail::adjacent_float_bits<false>(bits), where);
}

template<typename X, typename Y>
    requires detail::BinaryOperands<X, Y> && std::same_as<detail::binary_value_t<X, Y>, float>
[[nodiscard]] Float nextafter(X &&x, Y &&toward,
                              const std::source_location &where = std::source_location::current()) {
    const auto a = bitcast<std::uint32_t>(detail::as_expr<float>(std::forward<X>(x)), where);
    const auto b = bitcast<std::uint32_t>(detail::as_expr<float>(std::forward<Y>(toward)), where);
    const auto ma = a & 0x7fffffffu;
    const auto mb = b & 0x7fffffffu;
    UInt result = a;
    if_(ma <= 0x7f800000u, [&] {
        if_else((mb > 0x7f800000u) | (a == b) | ((ma == 0u) & (mb == 0u)), [&] {
            result = b;
        }, [&] {
            UInt ka = a | 0x80000000u;
            UInt kb = b | 0x80000000u;
            if_((a & 0x80000000u) != 0u, [&] { ka = ~a; });
            if_((b & 0x80000000u) != 0u, [&] { kb = ~b; });
            if_else(ka < kb, [&] { result = detail::adjacent_float_bits<true>(a); },
                            [&] { result = detail::adjacent_float_bits<false>(a); });
        });
    });
    return bitcast<float>(result, where);
}

} // namespace runes::dsl
