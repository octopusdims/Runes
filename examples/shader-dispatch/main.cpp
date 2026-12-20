// Polymorphic GPU materials using RUNES_STRUCT, RUNES_BINDING_GROUP, and DispatchTable.
// Renders three spheres with distinct surface models over a lit studio floor.
// Usage: runes-shader-dispatch [--backend interpreter|cpu|vulkan|metal] [--width W] [--height H] [--out materials.ppm]

#include "common/sequence.hpp"
#include <runes/math.hpp>

#include <array>
#include <cstdint>
#include <iostream>
#include <span>

using namespace runes;
using namespace runes::examples;

enum class MaterialKind : std::uint32_t { matte = 0, metal = 1, ceramic = 2 };

struct Sphere {
    float3 center;
    float radius;
    float3 albedo;
    std::uint32_t material;
};
RUNES_STRUCT(Sphere, center, radius, albedo, material);

struct ScenePass {
    ReadBuffer<Sphere> spheres;
    WriteBuffer<float4> image;
    std::uint32_t width;
    std::uint32_t height;
};
RUNES_BINDING_GROUP(ScenePass, spheres, image, width, height);

namespace {

Float3 sky_radiance(Float3 d) {
    const auto t = saturate(d.y * 0.5f + 0.5f);
    const auto base = lerp(dsl::make_float3(0.03f, 0.035f, 0.045f),
                           dsl::make_float3(0.16f, 0.20f, 0.28f), t);
    const auto sun = normalize(dsl::make_float3(-0.55f, 0.72f, 0.42f));
    return base + pow(saturate(dot(d, sun)), 36.f) * dsl::make_float3(2.4f, 1.9f, 1.4f);
}

// Host-side material types compiled into static device dispatch branches (no vtables).
struct MatteMaterial {
    static constexpr MaterialKind tag = MaterialKind::matte;
    static Float3 shade(Value<Sphere> s, Float3, Float3 n, Float3, Float3 light, Float shadow) {
        const auto ndotl = saturate(dot(n, light));
        const auto hemi = 0.5f + 0.5f * n.y;
        return s.albedo * (shadow * ndotl * 1.15f + lerp(0.07f, 0.24f, hemi));
    }
};

struct MetalMaterial {
    static constexpr MaterialKind tag = MaterialKind::metal;
    static Float3 shade(Value<Sphere> s, Float3, Float3 n, Float3 v, Float3 light, Float shadow) {
        const auto ndotl = saturate(dot(n, light));
        const auto ndotv = saturate(dot(n, v));
        const auto h = normalize(light + v);
        const auto refl = normalize(-v + 2.f * dot(v, n) * n);
        const auto fresnel = 0.35f + 0.65f * pow(1.f - ndotv, 4.f);
        const auto spec = pow(saturate(dot(n, h)), 80.f);
        return s.albedo * (shadow * (0.28f * ndotl + 1.8f * spec) + 0.95f * fresnel * sky_radiance(refl));
    }
};

struct CeramicMaterial {
    static constexpr MaterialKind tag = MaterialKind::ceramic;
    static Float3 shade(Value<Sphere> s, Float3 p, Float3 n, Float3 v, Float3 light, Float shadow) {
        const auto sx = sin(p.x * 9.f), sy = sin(p.y * 9.f), sz = sin(p.z * 9.f);
        const auto check = select(sx * sy * sz > 0.f, 1.f, 0.24f);
        const auto ndotl = saturate(dot(n, light));
        const auto ndotv = saturate(dot(n, v));
        const auto h = normalize(light + v);
        const auto coat = pow(saturate(dot(n, h)), 96.f);
        const auto refl = normalize(-v + 2.f * dot(v, n) * n);
        const auto fresnel = 0.04f + 0.45f * pow(1.f - ndotv, 5.f);
        return s.albedo * check * (shadow * ndotl * 0.95f + 0.14f)
             + dsl::make_float3(1.f, 0.98f, 0.95f) * (shadow * coat * 1.2f)
             + fresnel * sky_radiance(refl);
    }
};

using MaterialTable = DispatchTable<MatteMaterial, MetalMaterial, CeramicMaterial>;

} // namespace

int main(int argc, char **argv) {
    return run_example([&] {
        const auto backend = parse_backend_arg(argc, argv, default_compute_backend());
        const auto out_path = parse_value_arg(argc, argv, "--out");
        const auto width = parse_uint_arg(argc, argv, "--width", out_path ? 960u : 64u, 4096u);
        const auto height = parse_uint_arg(argc, argv, "--height", out_path ? 600u : 40u, 4096u);
        auto device = create_device_or_skip(backend);

        const std::array<std::uint32_t, 3> tags{
            static_cast<std::uint32_t>(MaterialKind::matte),
            static_cast<std::uint32_t>(MaterialKind::metal),
            static_cast<std::uint32_t>(MaterialKind::ceramic),
        };
        const DispatchCandidates active{tags};

        Callable<float3(float3)> aces_srgb = [](Float3 lin) {
            const auto x = lin * 0.95f;
            const auto m = saturate((x * (2.51f * x + 0.03f)) / (x * (2.43f * x + 0.59f) + 0.14f));
            return pow(max(m, dsl::make_float3(1e-5f, 1e-5f, 1e-5f)),
                       dsl::make_float3(0.4545f, 0.4545f, 0.4545f));
        };

        Kernel2D render = [active, aces_srgb](BindingGroup<ScenePass> pass) {
            set_block_size(8, 8);
            const auto id = dispatch_id().xy();
            if_(all(id.x < pass.width, id.y < pass.height), [&] {
                const auto aspect = cast<float>(pass.width) / cast<float>(pass.height);
                const auto uv = dsl::make_float2(
                    ((cast<float>(id.x) + 0.5f) / cast<float>(pass.width) * 2.f - 1.f) * aspect,
                    1.f - (cast<float>(id.y) + 0.5f) / cast<float>(pass.height) * 2.f);
                const auto ro = dsl::make_float3(0.f, 0.55f, 4.1f);
                const auto rd = normalize(dsl::make_float3(uv.x * 0.52f, uv.y * 0.52f - 0.08f, -1.f));
                const auto light = normalize(dsl::make_float3(-0.55f, 0.72f, 0.42f));

                Var<float> best_t = 1e6f;
                Var<std::uint32_t> hit_idx = 99u;
                for_(3u, [&](UInt k) {
                    const auto s = pass.spheres.read(k);
                    const auto oc = ro - s.center;
                    const auto b = dot(oc, rd);
                    const auto disc = b * b - (dot(oc, oc) - s.radius * s.radius);
                    if_(disc > 0.f, [&] {
                        const auto t = -b - sqrt(disc);
                        if_(all(t > 1e-3f, t < best_t), [&] {
                            best_t = t;
                            hit_idx = k;
                        });
                    });
                });

                const auto t_floor = select(rd.y < -1e-4f, (-0.75f - ro.y) / rd.y, 1e6f);
                const auto hit_floor = all(t_floor > 1e-3f, t_floor < best_t);

                Var<float3> color = sky_radiance(rd);
                if_(hit_idx < 3u, [&] {
                    if_(!hit_floor, [&] {
                        const auto s = pass.spheres.read(hit_idx);
                        const auto p = ro + rd * best_t;
                        const auto n = normalize(p - s.center);
                        Var<float> shadow = 1.f;
                        for_(3u, [&](UInt k) {
                            const auto o = pass.spheres.read(k);
                            const auto oc = (p + n * 1e-3f) - o.center;
                            const auto b = dot(oc, light);
                            const auto disc = b * b - (dot(oc, oc) - o.radius * o.radius);
                            if_(all(disc > 0.f, -b - sqrt(max(disc, 0.f)) > 1e-3f), [&] { shadow = 0.15f; });
                        });
                        color = MaterialTable::dispatch(
                            s.material, active,
                            [] { return dsl::make_float3(0.f, 0.f, 0.f); },
                            [&]<typename Mat> { return Mat::shade(s, p, n, -rd, light, shadow); });
                    });
                });
                if_(hit_floor, [&] {
                    const auto p = ro + rd * t_floor;
                    Var<float> shadow = 1.f;
                    for_(3u, [&](UInt k) {
                        const auto o = pass.spheres.read(k);
                        const auto oc = (p + dsl::make_float3(0.f, 1e-3f, 0.f)) - o.center;
                        const auto b = dot(oc, light);
                        const auto disc = b * b - (dot(oc, oc) - o.radius * o.radius);
                        if_(all(disc > 0.f, -b - sqrt(max(disc, 0.f)) > 1e-3f), [&] { shadow = 0.18f; });
                    });
                    const auto fade = 1.f / (1.f + (p.x * p.x + p.z * p.z) * 0.04f);
                    const auto floor_col = dsl::make_float3(0.09f, 0.095f, 0.105f) * (0.3f + 0.7f * shadow);
                    color = lerp(sky_radiance(rd), floor_col, fade);
                });

                const auto rgb = aces_srgb(color);
                pass.image.write(id.y * pass.width + id.x, dsl::make_float4(rgb.x, rgb.y, rgb.z, 1.f));
            });
        };

        const std::array<Sphere, 3> spheres_host{{
            {{-1.55f, 0.0f, -0.25f}, 0.75f, {0.82f, 0.27f, 0.16f}, static_cast<std::uint32_t>(MaterialKind::matte)},
            {{ 0.00f, 0.0f,  0.15f}, 0.75f, {0.95f, 0.72f, 0.36f}, static_cast<std::uint32_t>(MaterialKind::metal)},
            {{ 1.55f, 0.0f, -0.25f}, 0.75f, {0.85f, 0.88f, 0.92f}, static_cast<std::uint32_t>(MaterialKind::ceramic)},
        }};

        auto spheres = require(device.create_buffer<Sphere>(std::span{spheres_host}));
        auto image = device.create_buffer<float4>(static_cast<std::size_t>(width) * height);
        auto shader = require(device.compile(render));

        CommandEncoder commands;
        require(commands.dispatch(shader(ScenePass{spheres, image, width, height}),
                                  DispatchSize::two(width, height)));
        require(require(device.submit(std::move(commands))).wait());

        const auto pixels = require(image.download());
        if (out_path) write_ppm(*out_path, width, height, pixels);
        std::cout << device.name() << ": rendered " << width << 'x' << height
                  << " material gallery via DispatchTable\n";
    });
}
