#pragma once

#include <runes/struct.hpp>

namespace runes::raytracing {

struct RayData {
    float3 origin;
    float3 direction;
    float t_min{};
    float t_max{};
};

struct HitData {
    bool hit{};
    float t{};
    std::uint32_t instance_index{};
    std::uint32_t primitive_index{};
    float2 barycentrics;
};

} // namespace runes::raytracing

RUNES_STRUCT(runes::raytracing::RayData, origin, direction, t_min, t_max);
RUNES_STRUCT(runes::raytracing::HitData, hit, t, instance_index, primitive_index, barycentrics);
