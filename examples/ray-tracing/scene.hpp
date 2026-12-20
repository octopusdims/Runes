#pragma once

#include <runes/math.hpp>
#include <runes/dsl.hpp>
#include <array>
#include <cmath>
#include <vector>

namespace runes::examples {

// One full turn about the vertical (Y) axis. Frame N coincides with frame 0.
inline float2 trefoil_turn(float time) {
    const float angle = 6.2831853f * time;
    return {std::cos(angle), std::sin(angle)};
}

inline Float3 turn_y(Float3 v, Float2 cs) {
    return dsl::make_float3(cs.x * v.x + cs.y * v.z, v.y, cs.x * v.z - cs.y * v.x);
}

// Shared studio camera and lighting constants for ray queries and rasterization.
// World +Y points downward to match the Trefoil sweep orientation.
namespace trefoil_studio {
inline constexpr float floor_y = 3.08f;
inline constexpr float3 cam_eye{0.f, -2.75f, 12.0f};
inline constexpr float3 cam_right{1.f, 0.f, 0.f};
inline constexpr float3 cam_down{0.f, 0.964205f, 0.265157f};
inline constexpr float3 cam_forward{0.f, 0.265157f, -0.964205f};
inline constexpr float tan_half_fov_y = 0.365f;
inline constexpr float tan_half_fov_x = 0.584f; // 16:10 aspect
inline constexpr float cam_near = 0.5f;
inline constexpr float cam_far = 60.f;

inline Float3 studio_env(Float3 dir) {
    // Smooth dark charcoal backdrop with two softbox highlights.
    const auto up = saturate(-dir.y * 0.5f + 0.5f);
    const auto base = lerp(dsl::make_float3(0.014f, 0.015f, 0.018f),
                           dsl::make_float3(0.042f, 0.043f, 0.048f), up);
    const auto key_dir = normalize(dsl::make_float3(-0.62f, -0.64f, 0.45f));
    const auto fill_dir = normalize(dsl::make_float3(0.76f, -0.34f, -0.55f));
    const auto key_box = pow(saturate(dot(dir, key_dir)), 22.f);
    const auto fill_box = pow(saturate(dot(dir, fill_dir)), 14.f);
    return base + key_box * dsl::make_float3(2.4f, 1.95f, 1.45f)
                + fill_box * dsl::make_float3(0.55f, 0.72f, 0.95f);
}

inline Float3 shade_metal(Float3 n, Float3 view, Float3 light, Float3 env_refl,
                          Float shadow_vis, Float ao) {
    const auto copper = dsl::make_float3(0.84f, 0.38f, 0.17f);
    const auto spec_tint = dsl::make_float3(1.00f, 0.68f, 0.44f);
    const auto ndotl = saturate(dot(n, light));
    const auto ndotv = saturate(dot(n, view));
    const auto fresnel = 0.28f + 0.72f * pow(1.f - ndotv, 4.f);
    const auto h = normalize(light + view);
    const auto spec = pow(saturate(dot(n, h)), 72.f);
    const auto direct = shadow_vis * (copper * (ndotl * 0.62f) + spec_tint * (spec * 1.45f));
    const auto ambient = copper * (0.075f * ao) + env_refl * spec_tint * (0.58f * fresnel * (0.35f + 0.65f * ao));
    return direct + ambient;
}

inline Float3 shade_floor_base(Float3 p, Float3 light, Float shadow_vis, Float ao) {
    const auto r2 = p.x * p.x + p.z * p.z;
    const auto pool = 1.f / (1.f + r2 * 0.048f);
    const auto base = dsl::make_float3(0.036f, 0.037f, 0.042f);
    const auto lit = base * (0.32f * ao + shadow_vis * (0.95f * saturate(-light.y) * pool + 0.16f));
    return lit;
}

inline Float3 tone_map(Float3 lin) {
    const auto x = lin * 1.05f;
    const auto mapped = saturate((x * (2.51f * x + 0.03f)) / (x * (2.43f * x + 0.59f) + 0.14f));
    return pow(max(mapped, dsl::make_float3(1e-5f, 1e-5f, 1e-5f)),
               dsl::make_float3(0.4545f, 0.4545f, 0.4545f));
}
} // namespace trefoil_studio

// A periodic sweep with fine flutes. The two renderers share the exact same triangles.
struct Trefoil {
    std::vector<float3> points, normals;
    std::vector<std::array<unsigned, 3>> triangles;

    static float3 surface(float t, float angle) {
        using std::cos;
        using std::sin;
        const float3 center{sin(t) + 2 * sin(2 * t), cos(t) - 2 * cos(2 * t) + .47f, -sin(3 * t)};
        const float3 tangent{cos(t) + 4 * cos(2 * t), -sin(t) + 4 * sin(2 * t), -3 * cos(3 * t)};
        const auto side = normalize(cross(tangent, float3{0, 0, 1}));
        const auto up = normalize(cross(tangent, side));
        const auto radius = .465f + .014f * cos(18 * angle - 36 * t);
        return center + radius * (side * cos(angle) + up * sin(angle));
    }

    Trefoil() {
        constexpr unsigned rings = 720, sides = 180;
        constexpr float tau = 6.2831853f, h = .0005f;
        for (unsigned i = 0; i < rings; ++i) {
            for (unsigned j = 0; j < sides; ++j) {
                const float t = tau * i / rings, a = tau * j / sides;
                points.push_back(surface(t, a));
                normals.push_back(normalize(cross(surface(t, a + h) - surface(t, a - h),
                                                  surface(t + h, a) - surface(t - h, a))));
                const unsigned row = i * sides, next = (i + 1) % rings * sides, k = (j + 1) % sides;
                triangles.push_back({row + j, row + k, next + j});
                triangles.push_back({next + j, row + k, next + k});
            }
        }
    }
};

} // namespace runes::examples
