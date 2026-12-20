#pragma once

#include <runes/autodiff.hpp>
#include <runes/math.hpp>

#include <tuple>

namespace runes::examples::cornell_ad {

// 1-sample 3-bounce differentiable Monte Carlo path tracer in a 3D Cornell box.
// Random seeds (rng01, rng2) are passed explicitly so ad::grad differentiates
// the sampled path throughput and radiance with respect to wall albedos,
// sphere color, and ceiling emission.
inline Callable<float3(float2, float4, float2, float3, float3, float3, float3)> make_path_tracer() {
    return [](Float2 uv, Float4 rng01, Float2 rng2,
              Float3 left_col, Float3 right_col, Float3 sph_col, Float3 light_emit) {
        const auto s1_c = dsl::make_float3(-0.34f, -0.58f, -0.18f);
        const auto s1_r = 0.42f;
        const auto s2_c = dsl::make_float3(0.42f, -0.68f, 0.24f);
        const auto s2_r = 0.32f;

        auto bounce = [&](Float3 ro, Float3 rd, Float u1, Float u2) {
            const auto rx = 1.f / select(abs(rd.x) < 1e-4f, 1e-4f, rd.x);
            const auto ry = 1.f / select(abs(rd.y) < 1e-4f, 1e-4f, rd.y);
            const auto rz = 1.f / select(abs(rd.z) < 1e-4f, 1e-4f, rd.z);

            const auto tx = select(rd.x < 0.f, (-1.f - ro.x) * rx, (1.f - ro.x) * rx);
            const auto ty = select(rd.y < 0.f, (-1.f - ro.y) * ry, (1.f - ro.y) * ry);
            const auto tz_k = (-1.f - ro.z) * rz;
            const auto tz = select(tz_k > 1e-4f, tz_k, 1e4f);

            const auto hit_x = tx <= min(ty, tz);
            const auto hit_y = all(!hit_x, ty <= tz);
            const auto t_box = select(hit_x, tx, select(hit_y, ty, tz));

            const auto nx = select(rd.x < 0.f, dsl::make_float3(1.f, 0.f, 0.f), dsl::make_float3(-1.f, 0.f, 0.f));
            const auto ny = select(rd.y < 0.f, dsl::make_float3(0.f, 1.f, 0.f), dsl::make_float3(0.f, -1.f, 0.f));
            const auto n_box = select(hit_x, nx, select(hit_y, ny, dsl::make_float3(0.f, 0.f, 1.f)));
            const auto c_x = select(rd.x < 0.f, left_col, right_col);
            const auto c_box = select(hit_x, c_x, dsl::make_float3(0.76f, 0.74f, 0.70f));

            const auto oc1 = ro - s1_c;
            const auto b1 = dot(oc1, rd);
            const auto d1 = b1 * b1 - (dot(oc1, oc1) - s1_r * s1_r);
            const auto t1 = -b1 - sqrt(max(d1, 0.f));
            const auto hit_s1 = all(all(d1 > 0.f, t1 > 1e-3f), t1 < t_box);

            const auto oc2 = ro - s2_c;
            const auto b2 = dot(oc2, rd);
            const auto d2 = b2 * b2 - (dot(oc2, oc2) - s2_r * s2_r);
            const auto t2 = -b2 - sqrt(max(d2, 0.f));
            const auto t_cur = select(hit_s1, t1, t_box);
            const auto hit_s2 = all(all(d2 > 0.f, t2 > 1e-3f), t2 < t_cur);

            const auto t = select(hit_s2, t2, t_cur);
            const auto p = ro + rd * t;
            const auto n = select(hit_s2, (p - s2_c) / s2_r, select(hit_s1, (p - s1_c) / s1_r, n_box));

            const auto is_ceil = all(all(hit_y, rd.y > 0.f), all(!hit_s1, !hit_s2));
            const auto is_light = all(is_ceil, all(abs(p.x) < 0.38f, abs(p.z) < 0.38f));

            const auto hit_emit = select(is_light, light_emit, dsl::make_float3(0.f, 0.f, 0.f));
            const auto hit_albedo = select(is_light, dsl::make_float3(0.f, 0.f, 0.f),
                select(hit_s2, dsl::make_float3(0.84f, 0.82f, 0.78f),
                       select(hit_s1, sph_col, c_box)));

            const auto phi = 6.2831853f * u1;
            const auto r = sqrt(saturate(u2));
            const auto up_ref = select(abs(n.y) < 0.9f, dsl::make_float3(0.f, 1.f, 0.f),
                                       dsl::make_float3(1.f, 0.f, 0.f));
            const auto tang = normalize(cross(up_ref, n));
            const auto bitang = cross(n, tang);
            const auto next_rd = normalize(tang * (r * cos(phi)) + bitang * (r * sin(phi))
                                           + n * sqrt(max(1.f - u2, 1e-5f)));
            return std::tuple{p + n * 1e-3f, next_rd, hit_albedo, hit_emit};
        };

        const auto ro0 = dsl::make_float3(0.f, 0.f, 3.25f);
        const auto rd0 = normalize(dsl::make_float3(uv.x * 0.85f, uv.y * 0.85f, -1.75f));
        const auto [ro1, rd1, a0, e0] = bounce(ro0, rd0, rng01.x, rng01.y);
        const auto [ro2, rd2, a1, e1] = bounce(ro1, rd1, rng01.z, rng01.w);
        const auto [ro3, rd3, a2, e2] = bounce(ro2, rd2, rng2.x, rng2.y);
        return e0 + a0 * (e1 + a1 * e2);
    };
}

inline Float hash01(UInt x) {
    const auto h = ((x ^ (x >> 16u)) * 0x45d9f3bu);
    const auto h2 = ((h ^ (h >> 16u)) * 0x45d9f3bu);
    return cast<float>((h2 ^ (h2 >> 16u)) & 0x00ffffffu) * (1.f / 16777216.f);
}

} // namespace runes::examples::cornell_ad
