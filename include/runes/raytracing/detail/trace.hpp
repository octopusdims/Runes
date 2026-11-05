#pragma once

#include <runes/raytracing/ray.hpp>
#include <runes/dsl/operators.hpp>
#include <runes/dsl/detail/resource_argument.hpp>

namespace runes::dsl::detail {

template <ResourceIndexArgument M>
[[nodiscard]] ast::NodeId record_trace(RecordingContext &owner, std::uint32_t parameter, const Ray &ray, M &&mask,
                                       bool closest, SourceLocation location) {
    const auto origin = detail::as_value<float3>(ray.origin);
    const auto direction = detail::as_value<float3>(ray.direction);
    const auto origin_tmin = make_float4(extract<0>(origin), extract<1>(origin),
                                   extract<2>(origin), ray.t_min);
    const auto direction_tmax = make_float4(extract<0>(direction), extract<1>(direction),
                                      extract<2>(direction), ray.t_max);
    const auto cull_mask = detail::resource_index(std::forward<M>(mask), location);
    return owner.trace(parameter, origin_tmin.node(), direction_tmax.node(),
                       cull_mask.node(), closest, std::move(location));
}

} // namespace runes::dsl::detail
