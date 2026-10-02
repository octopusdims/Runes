#pragma once

#include <runes/dsl.hpp>

namespace runes::tests {

// Integer snapshots cannot be removed by the former scalar-bool if fusion.
// The old M4 generator returned 1 here; the interpreter returns 4.
inline auto integer_condition_iterations() {
    Var<std::uint32_t> count = 0u;
    for_(1u, [&](auto) {
        Var<std::uint32_t> inner = 0u;
        loop_([&] {
            count.store(count.load() + (1u));
            UInt inner_done = cast<std::uint32_t>(inner.load() >= 5u);
            if_(cast<bool>(inner_done), [&] { break_(); });
            inner.store(inner.load() + (1u));
            if_(inner.load() == 2u, [&] { continue_(); });
            UInt early_done = cast<std::uint32_t>(inner.load() == 4u);
            if_(cast<bool>(early_done), [&] { break_(); });
        });
    });
    return count.load();
}

inline auto local_lifetime_values() {
    Var<std::uint32_t> zero_sum = 0u, initialized_sum = 0u, reentry_sum = 0u;
    for_(3u, [&](auto iteration) {
        Var<bool> flag;
        Var<std::int32_t> integer;
        Var<std::uint32_t> natural;
        Var<float> scalar;
        Var<runes::uint3> vector;
        dsl::Var<float3x3> matrix;
        zero_sum.store(zero_sum.load() + (cast<std::uint32_t>(flag.load()) + cast<std::uint32_t>(integer.load()) +
                    natural.load() + cast<std::uint32_t>(scalar.load())));
        zero_sum.store(zero_sum.load() + (dsl::extract<0u>(vector.load()) + dsl::extract<1u>(vector.load()) +
                    dsl::extract<2u>(vector.load())));
        const auto matrix_total = [&](auto column) {
            return dsl::extract<0u>(column) + dsl::extract<1u>(column) +
                   dsl::extract<2u>(column);
        };
        zero_sum.store(zero_sum.load() + (cast<std::uint32_t>(matrix_total(dsl::extract<0u>(matrix.load())) +
                    matrix_total(dsl::extract<1u>(matrix.load())) +
                    matrix_total(dsl::extract<2u>(matrix.load())))));
        flag.store(true);
        integer.store(2);
        natural.store(3u);
        scalar.store(4.0f);
        vector.store(uint3{5u, 6u, 7u});
        matrix.store(dsl::make_float3x3(float3{1.0f, 2.0f, 3.0f},
                                  float3{4.0f, 5.0f, 6.0f},
                                  float3{7.0f, 8.0f, 9.0f}));
        Var<std::uint32_t> initialized = iteration + 3u;
        initialized_sum.store(initialized_sum.load() + (initialized.load()));
        initialized.store(100u);
        if_(iteration == 1u, [&] { continue_(); });
        Var<std::uint32_t> after_continue;
        zero_sum.store(zero_sum.load() + (after_continue.load()));
        after_continue.store(13u);
    });
    for_(3u, [&](auto outer) {
        UInt begin = outer, end = outer + 3u;
        for_(begin, end, [&](auto index) {
            if_(index == begin + 1u, [&] { continue_(); });
            UInt after_continue = index + 1u;
            reentry_sum.store(reentry_sum.load() + (after_continue));
        });
    });
    return dsl::make_float4(cast<float>(zero_sum.load()), cast<float>(initialized_sum.load()),
                            cast<float>(reentry_sum.load()),
                            cast<float>(integer_condition_iterations()));
}

} // namespace runes::tests
