#pragma once
#include <runes/math/types.hpp>
#include <array>
#include <span>

namespace runes::tests::curves {
inline const std::array straight{float4{0, -2, 0, .25f}, float4{0, -1, 0, .25f}, float4{0, 0, 0, .25f},
                                 float4{0, 1, 0, .25f}};
inline const std::array curved{float4{-.2f, -2, .2f, .1f}, float4{-.1f, -1, 0, .2f}, float4{.1f, 0, .1f, .3f},
                               float4{.4f, 1, -.1f, .15f}};
inline const std::array normals{float3{.1f, 0, 1}, float3{0, .1f, 1}, float3{-.1f, 0, 1}, float3{0, -.1f, 1}};
inline const auto &controls(unsigned geometry) { return geometry % 2 ? curved : straight; }
inline std::span<const float3> orientation(unsigned geometry) {
    return geometry >= 2 ? std::span{normals} : std::span<const float3>{};
}
inline constexpr unsigned geometry_count = 4, samples = 17;
inline const float3 direction{.07f, -.03f, -2.f};
inline float3 origin(unsigned geometry, unsigned sample) {
    // Evaluate the source B-spline directly, independently of preparation code.
    const double u = (double(sample) + .5) / samples, v = 1. - u;
    const std::array weights{v * v * v / 6., (3. * u * u * u - 6. * u * u + 4.) / 6.,
                             (-3. * u * u * u + 3. * u * u + 3. * u + 1.) / 6., u * u * u / 6.};
    float3 result;
    for (unsigned a = 0; a != 3; ++a) {
        double value = 0.;
        for (unsigned i = 0; i != 4; ++i)
            value += controls(geometry)[i][a] * weights[i];
        result[a] = static_cast<float>(value);
    }
    result[2] += 3.f;
    return result;
}
} // namespace runes::tests::curves
