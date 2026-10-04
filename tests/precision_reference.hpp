#pragma once

// Test-only numeric oracle. It enumerates format values and rounds by distance,
// independently of the production integer-bit conversion algorithms.
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>

namespace precision_reference {

inline long double magnitude(std::uint16_t code, bool bf16) {
    const unsigned fraction_bits = bf16 ? 7 : 10;
    const unsigned bias = bf16 ? 127 : 15;
    const unsigned exponent = code >> fraction_bits;
    const unsigned fraction = code & ((1u << fraction_bits) - 1);
    if (!exponent)
        return std::ldexp(static_cast<long double>(fraction),
                          1 - static_cast<int>(bias) - static_cast<int>(fraction_bits));
    // For the infinity code this gives the virtual next finite binade, used
    // solely to locate the overflow midpoint for nearest-even rounding.
    return std::ldexp(1.L + std::ldexp(static_cast<long double>(fraction),
                                      -static_cast<int>(fraction_bits)),
                      static_cast<int>(exponent) - static_cast<int>(bias));
}

inline std::uint16_t encode(float value, bool bf16) {
    const auto infinity = static_cast<std::uint16_t>(bf16 ? 0x7f80 : 0x7c00);
    const auto sign = static_cast<std::uint16_t>(std::signbit(value) ? 0x8000 : 0);
    if (std::isnan(value)) return bf16 ? 0x7fc0 : 0x7e00;
    if (std::isinf(value)) return sign | infinity;
    const auto x = std::fabs(static_cast<long double>(value));
    if (x >= magnitude(infinity, bf16)) return sign | infinity;
    unsigned lo = 0, hi = infinity;
    while (lo < hi) {
        const unsigned mid = lo + (hi - lo) / 2;
        if (magnitude(static_cast<std::uint16_t>(mid), bf16) < x) lo = mid + 1;
        else hi = mid;
    }
    if (lo == 0) return sign;
    const auto down = x - magnitude(static_cast<std::uint16_t>(lo - 1), bf16);
    const auto up = magnitude(static_cast<std::uint16_t>(lo), bf16) - x;
    const unsigned rounded = down < up || (down == up && (lo & 1)) ? lo - 1 : lo;
    return sign | static_cast<std::uint16_t>(rounded);
}

inline float decode(std::uint16_t bits, bool bf16) {
    const auto absolute = static_cast<std::uint16_t>(bits & 0x7fff);
    const auto infinity = static_cast<std::uint16_t>(bf16 ? 0x7f80 : 0x7c00);
    if (absolute > infinity) return std::bit_cast<float>(0x7fc00000u);
    if (absolute == infinity)
        return std::copysign(std::numeric_limits<float>::infinity(), bits & 0x8000 ? -1.f : 1.f);
    return std::copysign(static_cast<float>(magnitude(absolute, bf16)), bits & 0x8000 ? -1.f : 1.f);
}

inline float quantize(float value, bool bf16) { return decode(encode(value, bf16), bf16); }

} // namespace precision_reference
