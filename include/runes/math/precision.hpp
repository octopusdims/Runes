#pragma once

#include <bit>
#include <cstdint>

namespace runes::precision {

// Binary16/bfloat16 interchange conversions: nearest, ties to even; signed
// zeros, infinities and representable subnormals are preserved. Every NaN is
// converted to the canonical positive quiet NaN of the destination format.
// Integer operations avoid dependence on the host's floating rounding mode.
[[nodiscard]] inline constexpr std::uint16_t encode_f16(float value) noexcept {
    const auto bits = std::bit_cast<std::uint32_t>(value);
    const auto sign = (bits >> 16) & 0x8000u;
    const auto magnitude = bits & 0x7fffffffu;
    if (magnitude > 0x7f800000u) return 0x7e00u;
    if (magnitude >= 0x477ff000u) return static_cast<std::uint16_t>(sign | 0x7c00u);
    if (magnitude >= 0x38800000u) {
        const auto rounded = magnitude + 0xfffu + ((magnitude >> 13) & 1u);
        return static_cast<std::uint16_t>(sign | ((rounded >> 13) - 0x1c000u));
    }
    if (magnitude < 0x33000000u) return static_cast<std::uint16_t>(sign);
    const auto mantissa = (magnitude & 0x7fffffu) | 0x800000u;
    const auto shift = 126u - (magnitude >> 23); // 14..24, never an invalid shift
    const auto rounded = mantissa + (1u << (shift - 1u)) - 1u + ((mantissa >> shift) & 1u);
    return static_cast<std::uint16_t>(sign | (rounded >> shift));
}

[[nodiscard]] inline constexpr float decode_f16(std::uint16_t value) noexcept {
    const auto sign = static_cast<std::uint32_t>(value & 0x8000u) << 16;
    const auto exponent = (value >> 10) & 31u;
    auto fraction = static_cast<std::uint32_t>(value & 0x3ffu);
    if (exponent == 31u)
        return std::bit_cast<float>(fraction ? 0x7fc00000u : sign | 0x7f800000u);
    if (exponent != 0u)
        return std::bit_cast<float>(sign | ((exponent + 112u) << 23) | (fraction << 13));
    if (fraction == 0u) return std::bit_cast<float>(sign);
    std::uint32_t widened_exponent = 113u;
    while (fraction < 0x400u) { fraction <<= 1; --widened_exponent; }
    return std::bit_cast<float>(sign | (widened_exponent << 23) | ((fraction & 0x3ffu) << 13));
}

[[nodiscard]] inline constexpr std::uint16_t encode_bf16(float value) noexcept {
    const auto bits = std::bit_cast<std::uint32_t>(value);
    if ((bits & 0x7fffffffu) > 0x7f800000u) return 0x7fc0u;
    return static_cast<std::uint16_t>((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}

[[nodiscard]] inline constexpr float decode_bf16(std::uint16_t value) noexcept {
    return std::bit_cast<float>((value & 0x7fffu) > 0x7f80u ? 0x7fc00000u :
                               static_cast<std::uint32_t>(value) << 16);
}

} // namespace runes::precision
