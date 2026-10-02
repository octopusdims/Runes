#pragma once

#include <runes/dsl/detail/callable_struct.hpp>

namespace runes::dsl {

struct Hit {
    Bool hit;
    Float t;
    UInt instance_index;
    UInt primitive_index;
    Float2 barycentrics;

    template<std::size_t I> requires(I < 5)
    [[nodiscard]] const auto &get() const noexcept {
        if constexpr (I == 0) { return hit; }
        else if constexpr (I == 1) { return t; }
        else if constexpr (I == 2) { return instance_index; }
        else if constexpr (I == 3) { return primitive_index; }
        else { return barycentrics; }
    }
};


namespace detail {
template<> struct callable_struct<Hit> : callable_struct<Struct<bool, float, std::uint32_t, std::uint32_t, float2>> {
    static Hit wrap(FunctionBuilder &builder, const std::vector<ir::NodeId> &nodes) {
        return {adopt_value<bool>(builder, nodes[0]), adopt_value<float>(builder, nodes[1]),
                adopt_value<std::uint32_t>(builder, nodes[2]), adopt_value<std::uint32_t>(builder, nodes[3]),
                adopt_value<float2>(builder, nodes[4])};
    }
};
} // namespace detail

} // namespace runes::dsl
