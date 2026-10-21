#pragma once

#include <runes/dsl/record.hpp>

namespace runes::dsl {
struct HitData {
    bool hit{};
    float t{};
    std::uint32_t instance_index{};
    std::uint32_t primitive_index{};
    float2 barycentrics{};
};
} // namespace runes::dsl
RUNES_RECORD(runes::dsl::HitData, hit, t, instance_index, primitive_index, barycentrics);
namespace runes::dsl {
using Hit = Value<HitData>;
} // namespace runes::dsl
