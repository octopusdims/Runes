#pragma once

#include <runes/dsl.hpp>

namespace runes::tests {

// Integer snapshots cannot be removed by the former scalar-bool if fusion.
// The old M4 generator returned 1 here; the interpreter returns 4.
inline auto integer_condition_iterations() {
    UInt count = 0u;
    for_(1u, [&](auto) {
        UInt inner = 0u;
        loop_([&] {
            count += 1u;
            UInt inner_done = cast<std::uint32_t>(inner >= 5u);
            if_(cast<bool>(inner_done), [&] { break_(); });
            inner += 1u;
            if_(inner == 2u, [&] { continue_(); });
            UInt early_done = cast<std::uint32_t>(inner == 4u);
            if_(cast<bool>(early_done), [&] { break_(); });
        });
    });
    return count;
}

inline auto local_lifetime_values() {
    UInt zero_sum = 0u, initialized_sum = 0u, reentry_sum = 0u;
    for_(3u, [&](auto iteration) {
        Bool flag;
        Int integer;
        UInt natural;
        Float scalar;
        UInt3 vector;
        dsl::Var<float3x3> matrix;
        zero_sum += cast<std::uint32_t>(flag) + cast<std::uint32_t>(integer) +
                    natural + cast<std::uint32_t>(scalar);
        zero_sum += dsl::extract<0u>(vector) + dsl::extract<1u>(vector) +
                    dsl::extract<2u>(vector);
        const auto matrix_total = [&](auto column) {
            return dsl::extract<0u>(column) + dsl::extract<1u>(column) +
                   dsl::extract<2u>(column);
        };
        zero_sum += cast<std::uint32_t>(matrix_total(dsl::extract<0u>(matrix)) +
                    matrix_total(dsl::extract<1u>(matrix)) +
                    matrix_total(dsl::extract<2u>(matrix)));
        flag = true;
        integer = 2;
        natural = 3u;
        scalar = 4.0f;
        vector = uint3{5u, 6u, 7u};
        matrix = dsl::make_float3x3(float3{1.0f, 2.0f, 3.0f},
                                  float3{4.0f, 5.0f, 6.0f},
                                  float3{7.0f, 8.0f, 9.0f});
        UInt initialized = iteration + 3u;
        initialized_sum += initialized;
        initialized = 100u;
        if_(iteration == 1u, [&] { continue_(); });
        UInt after_continue;
        zero_sum += after_continue;
        after_continue = 13u;
    });
    for_(3u, [&](auto outer) {
        UInt begin = outer, end = outer + 3u;
        for_(begin, end, [&](auto index) {
            if_(index == begin + 1u, [&] { continue_(); });
            UInt after_continue = index + 1u;
            reentry_sum += after_continue;
        });
    });
    return dsl::make_float4(cast<float>(zero_sum), cast<float>(initialized_sum),
                            cast<float>(reentry_sum),
                            cast<float>(integer_condition_iterations()));
}

} // namespace runes::tests
