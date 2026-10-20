#pragma once
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <tuple>
#include <utility>

namespace runes::algorithms {
// A single traversal, including multiple output projections. Host-only and
// usable by description/import code without linking Runtime.
template <class... In, class... Out, class F>
void host_map(std::tuple<std::span<In>...> inputs, std::tuple<std::span<Out>...> outputs, F function) {
    static_assert(sizeof...(In) && sizeof...(Out));
    const auto count = std::get<0>(inputs).size();
    std::apply(
        [&](auto... v) {
            if (((v.size() != count) || ...)) throw std::invalid_argument("map input length mismatch");
        },
        inputs);
    std::apply(
        [&](auto... v) {
            if (((v.size() != count) || ...)) throw std::invalid_argument("map output length mismatch");
        },
        outputs);
    const auto overlap = [](auto a, auto b, bool exact_allowed) {
        const auto x = reinterpret_cast<std::uintptr_t>(a.data()), y = reinterpret_cast<std::uintptr_t>(b.data());
        if (a.size_bytes() && b.size_bytes() && x < y + b.size_bytes() && y < x + a.size_bytes() &&
            !(exact_allowed && x == y && a.size_bytes() == b.size_bytes() && sizeof(a[0]) == sizeof(b[0])))
            throw std::invalid_argument("map ranges overlap");
    };
    const auto validate_inputs = [&](auto out) {
        std::apply([&](auto... in) { (overlap(out, in, true), ...); }, inputs);
    };
    std::apply([&](auto... out) { (validate_inputs(out), ...); }, outputs);
    [&]<std::size_t... I>(std::index_sequence<I...>) {
        // GCC 14: avoid pack I inside nested non-template lambda + if constexpr.
        auto check = [&]<std::size_t A, std::size_t B>() {
            if constexpr (B > A) overlap(std::get<A>(outputs), std::get<B>(outputs), false);
        };
        (
            [&]<std::size_t A>() {
                (check.template operator()<A, I>(), ...);
            }.template operator()<I>(),
            ...);
        for (std::size_t i = 0; i < count; ++i) {
            auto values = std::apply([&](auto... v) { return function(v[i]...); }, inputs);
            ((std::get<I>(outputs)[i] = std::get<I>(values)), ...);
        }
    }(std::index_sequence_for<Out...>{});
}
} // namespace runes::algorithms
