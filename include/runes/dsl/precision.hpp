#pragma once

#include <runes/dsl/stmt.hpp>

namespace runes::dsl {

// Portable format conversions expressed entirely with existing integer IR and
// bitcasts. These are storage conversions, not native half arithmetic types.
// Nearest, ties to even; preserve signed zero/infinity/subnormals; canonical
// positive quiet NaNs (f16=0x7e00, bf16=0x7fc0, f32=0x7fc00000).
[[nodiscard]] inline UInt fp16_bits(Float value) {
    const auto bits = bitcast<std::uint32_t>(value);
    const auto sign = (bits >> 16u) & 0x8000u;
    const auto magnitude = bits & 0x7fffffffu;
    Var<std::uint32_t> result = sign;
    if_else(magnitude > 0x7f800000u, [&] { result.store(0x7e00u); }, [&] {
        if_else(magnitude >= 0x477ff000u, [&] { result.store(sign | 0x7c00u); }, [&] {
            if_else(magnitude >= 0x38800000u, [&] {
                const auto rounded = magnitude + 0xfffu + ((magnitude >> 13u) & 1u);
                result.store(sign | ((rounded >> 13u) - 0x1c000u));
            }, [&] {
                if_(magnitude >= 0x33000000u, [&] {
                    const auto mantissa = (magnitude & 0x7fffffu) | 0x800000u;
                    const auto shift = 126u - (magnitude >> 23u); // 14..24
                    const auto bias = (def(1u) << (shift - 1u)) - 1u;
                    result.store(sign | ((mantissa + bias + ((mantissa >> shift) & 1u)) >> shift));
                });
            });
        });
    });
    return result.load();
}

// Only the low sixteen input bits participate; callers may read either half
// of a packed word by shifting it before conversion.
[[nodiscard]] inline Float fp16_value(UInt value) {
    const auto sign = (value & 0x8000u) << 16u;
    const auto exponent = (value >> 10u) & 31u;
    const auto fraction = value & 0x3ffu;
    Var<std::uint32_t> result = sign;
    if_else(exponent == 31u, [&] {
        if_else(fraction != 0u, [&] { result.store(0x7fc00000u); },
                [&] { result.store(sign | 0x7f800000u); });
    }, [&] {
        if_else(exponent != 0u, [&] {
            result.store(sign | ((exponent + 112u) << 23u) | (fraction << 13u));
        }, [&] {
            if_(fraction != 0u, [&] {
                Var<std::uint32_t> mantissa = fraction;
                Var<std::uint32_t> widened_exponent = 113u;
                while_([&] { return mantissa.load() < 0x400u; }, [&] {
                    mantissa.store(mantissa.load() << 1u);
                    widened_exponent.store(widened_exponent.load() - 1u);
                });
                result.store(sign | (widened_exponent.load() << 23u) | ((mantissa.load() & 0x3ffu) << 13u));
            });
        });
    });
    return bitcast<float>(result.load());
}

[[nodiscard]] inline UInt bf16_bits(Float value) {
    const auto bits = bitcast<std::uint32_t>(value);
    Var<std::uint32_t> result = (bits + 0x7fffu + ((bits >> 16u) & 1u)) >> 16u;
    if_((bits & 0x7fffffffu) > 0x7f800000u, [&] { result.store(0x7fc0u); });
    return result.load();
}

[[nodiscard]] inline Float bf16_value(UInt value) {
    Var<std::uint32_t> result = value << 16u;
    if_((value & 0x7fffu) > 0x7f80u, [&] { result.store(0x7fc00000u); });
    return bitcast<float>(result.load());
}

} // namespace runes::dsl
