#pragma once

#include <runes/dsl/stmt.hpp>

namespace runes::dsl {

namespace detail {

// Integer classification and stepping also preserve subnormal and NaN bit patterns.
template<bool Up>
[[nodiscard]] inline UInt adjacent_float_bits(const Value<std::uint32_t> &bits) {
    // Keep repeated directed-rounding calls out of the shader's control-flow
    // graph. All candidates use unsigned arithmetic, so even discarded steps
    // at zero, infinity and NaN are well-defined and preserve their bit patterns.
    const auto magnitude = bits & 0x7fffffffu;
    const auto negative = (bits & 0x80000000u) != 0u;
    const auto negative_word = cast<std::uint32_t>(negative);
    const auto step = Up ? (1u - 2u * negative_word) : (2u * negative_word - 1u);
    const auto stepped = bits + step;
    const auto zero_mask = 0u - cast<std::uint32_t>(magnitude == 0u);
    const auto zero_value = Up ? 1u : 0x80000001u;
    const auto candidate = (stepped & ~zero_mask) | (zero_value & zero_mask);
    const auto valid = (magnitude <= 0x7f800000u) & (bits != (Up ? 0x7f800000u : 0xff800000u));
    const auto valid_mask = 0u - cast<std::uint32_t>(valid);
    return (candidate & valid_mask) | (bits & ~valid_mask);
}

} // namespace detail

template<typename X>
    requires detail::is_value_v<X> && std::same_as<detail::dsl_value_type_t<X>, float>
[[nodiscard]] Float next_float_up(X &&x,
                                  const std::source_location &where = std::source_location::current()) {
    const auto bits = bitcast<std::uint32_t>(std::forward<X>(x), where);
    return bitcast<float>(detail::adjacent_float_bits<true>(bits), where);
}

template<typename X>
    requires detail::is_value_v<X> && std::same_as<detail::dsl_value_type_t<X>, float>
[[nodiscard]] Float next_float_down(X &&x,
                                    const std::source_location &where = std::source_location::current()) {
    const auto bits = bitcast<std::uint32_t>(std::forward<X>(x), where);
    return bitcast<float>(detail::adjacent_float_bits<false>(bits), where);
}

template<typename X, typename Y>
    requires detail::BinaryOperands<X, Y> && std::same_as<detail::binary_value_t<X, Y>, float>
[[nodiscard]] Float nextafter(X &&x, Y &&toward,
                              const std::source_location &where = std::source_location::current()) {
    const auto a = bitcast<std::uint32_t>(detail::as_value<float>(std::forward<X>(x)), where);
    const auto b = bitcast<std::uint32_t>(detail::as_value<float>(std::forward<Y>(toward)), where);
    const auto ma = a & 0x7fffffffu;
    const auto mb = b & 0x7fffffffu;
    Var<std::uint32_t> result = a;
    if_(ma <= 0x7f800000u, [&] {
        if_else((mb > 0x7f800000u) | (a == b) | ((ma == 0u) & (mb == 0u)), [&] {
            result.store(b);
        }, [&] {
            Var<std::uint32_t> ka = a | 0x80000000u;
            Var<std::uint32_t> kb = b | 0x80000000u;
            if_((a & 0x80000000u) != 0u, [&] { ka.store(~a); });
            if_((b & 0x80000000u) != 0u, [&] { kb.store(~b); });
            if_else(ka.load() < kb.load(), [&] { result.store(detail::adjacent_float_bits<true>(a)); },
                            [&] { result.store(detail::adjacent_float_bits<false>(a)); });
        });
    });
    return bitcast<float>(result.load(), where);
}

} // namespace runes::dsl
