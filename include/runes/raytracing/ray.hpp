#pragma once

#include <runes/dsl/detail/callable_struct.hpp>

namespace runes::dsl {

struct Ray {
    Float3 origin;
    Float3 direction;
    Float t_min;
    Float t_max;

    template<std::size_t I> requires(I < 4)
    [[nodiscard]] const auto &get() const noexcept {
        if constexpr (I == 0) { return origin; }
        else if constexpr (I == 1) { return direction; }
        else if constexpr (I == 2) { return t_min; }
        else { return t_max; }
    }
};


namespace detail {
template<> struct callable_struct<Ray> : callable_struct<Struct<float3, float3, float, float>> {
    static Ray wrap(FunctionBuilder &builder, const std::vector<ir::NodeId> &nodes) {
        return {detail::adopt_value<float3>(builder, nodes[0]), detail::adopt_value<float3>(builder, nodes[1]),
                detail::adopt_value<float>(builder, nodes[2]), detail::adopt_value<float>(builder, nodes[3])};
    }
};
} // namespace detail

} // namespace runes::dsl
