#pragma once

#include <runes/dsl/record.hpp>

namespace runes::dsl {
struct RayData {
    float3 origin{};
    float3 direction{};
    float t_min{};
    float t_max{};
};
} // namespace runes::dsl
RUNES_RECORD(runes::dsl::RayData, origin, direction, t_min, t_max);
namespace runes::dsl {
using Ray = Value<RayData>;
} // namespace runes::dsl
