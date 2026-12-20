// A fluted metal trefoil over a glossy slate floor. Hardware ray queries
// evaluate primary hits, glossy floor/self reflections, soft shadows, and AO.
// Usage: runes-ray-queries [--backend vulkan|metal|cpu] [--out query.ppm]
#include "common/sequence.hpp"
#include "scene.hpp"
#include <runes/raytracing.hpp>

using namespace runes;
using namespace runes::examples;
using namespace runes::examples::trefoil_studio;

int main(int argc, char **argv) {
    return run_example([&] {
        auto device = create_device_or_skip(parse_backend_arg(argc, argv, default_graphics_backend()), false);
        auto extension = raytracing::create_device(device);
        if (!extension && (extension.error().code == ErrorCode::unsupported ||
                           extension.error().code == ErrorCode::backend_unavailable))
            throw BackendUnavailable{extension.error().describe()};
        auto rt = require(std::move(extension));
        const Trefoil knot;
        std::vector<unsigned> indices;
        for (auto tri : knot.triangles) indices.insert(indices.end(), tri.begin(), tri.end());
        const auto usage = BufferUsage::acceleration_build_input;
        auto vertices = require(device.create_buffer<float3>(std::span{knot.points}, usage));
        auto elements = require(device.create_buffer<unsigned>(std::span{indices}, usage));
        const auto mesh = require(rt.create_mesh(vertices, elements));
        std::array instances{raytracing::Instance{.mesh = mesh}};
        std::vector<float3> normals;
        for (auto tri : knot.triangles)
            for (auto i : tri) normals.push_back(knot.normals[i]);
        const auto table = require(device.create_buffer<float3>(std::span{normals}));

        Kernel2D render = [](AccelRef scene, BufferRead<float3> table, BufferWrite<float4> image, Float2 turn) {
            const auto id = dispatch_id(), size = dispatch_size();
            const auto pixel = id.y * size.x + id.x;
            Var seed = pixel * 747796405u + 1u;
            auto sample = [&] {
                seed = seed * 747796405u + 2891336453u;
                const auto w = ((seed >> ((seed >> 28u) + 4u)) ^ seed) * 277803737u;
                return cast<float>(((w >> 22u) ^ w) >> 9u) * 0x1p-23f;
            };
            auto hit_normal = [&](const auto &hit) {
                const auto i = 3u * hit.primitive_index;
                const auto uv = hit.barycentrics;
                const auto local = normalize(table.read(i) * (1.f - uv.x - uv.y)
                                           + table.read(i + 1u) * uv.x + table.read(i + 2u) * uv.y);
                return turn_y(local, turn);
            };
            auto jitter_hemi = [&](Float3 n) {
                const auto phi = 6.2831853f * sample(), a = 2.f * sample() - 1.f;
                const auto r = sqrt(max(0.f, 1.f - a * a));
                return normalize(n + dsl::make_float3(r * cos(phi), r * sin(phi), a));
            };

            Var sum = float3{};
            const unsigned spp = 64u;
            for_(spp, [&](UInt) {
                const auto ndc_x = ((cast<float>(id.x) + sample()) / cast<float>(size.x)) * 2.f - 1.f;
                const auto ndc_y = ((cast<float>(id.y) + sample()) / cast<float>(size.y)) * 2.f - 1.f;
                const auto rd = normalize(cam_forward + cam_right * (ndc_x * tan_half_fov_x)
                                                      + cam_down * (ndc_y * tan_half_fov_y));
                const auto light = normalize(dsl::make_float3(-0.62f + 0.22f * (sample() - 0.5f),
                                                              -0.64f + 0.22f * (sample() - 0.5f),
                                                               0.45f + 0.22f * (sample() - 0.5f)));
                const auto hit = scene.trace_closest(Ray{cam_eye, rd, cam_near, cam_far});
                const auto t_floor = select(rd.y > 1e-4f, (floor_y - cam_eye.y()) / rd.y, cam_far + 1.f);
                const auto hit_floor = all(all(t_floor > cam_near, t_floor < cam_far),
                                           select(hit.hit, t_floor < hit.t, Bool{true}));

                Var color = studio_env(rd);
                if_(hit.hit, [&] {
                    if_(!hit_floor, [&] {
                        const auto n = hit_normal(hit);
                        const auto p = cam_eye + rd * hit.t + 0.002f * n;
                        const auto shadow = scene.occluded(Ray{p, light, 0.002f, 20.f});
                        const auto ao_hit = scene.occluded(Ray{p, jitter_hemi(n), 0.002f, 2.2f});
                        const auto refl_dir = normalize(rd - 2.f * dot(rd, n) * n
                                                        + 0.06f * jitter_hemi(n));
                        const auto sec = scene.trace_closest(Ray{p, refl_dir, 0.002f, 20.f});
                        Var env_r = studio_env(refl_dir);
                        if_(sec.hit, [&] {
                            const auto sn = hit_normal(sec);
                            const auto sp = p + refl_dir * sec.t + 0.002f * sn;
                            const auto s_sh = scene.occluded(Ray{sp, light, 0.002f, 20.f});
                            const auto sr = normalize(refl_dir - 2.f * dot(refl_dir, sn) * sn);
                            env_r = shade_metal(sn, -refl_dir, light, studio_env(sr),
                                                select(s_sh, 0.f, 1.f), 0.75f);
                        });
                        color = shade_metal(n, -rd, light, env_r,
                                            select(shadow, 0.f, 1.f), select(ao_hit, 0.22f, 1.f));
                    });
                });
                if_(hit_floor, [&] {
                    const auto p = cam_eye + rd * t_floor;
                    const auto fn = dsl::make_float3(0.f, -1.f, 0.f);
                    const auto po = p + 0.002f * fn;
                    const auto shadow = scene.occluded(Ray{po, light, 0.002f, 24.f});
                    const auto ao_hit = scene.occluded(Ray{po, jitter_hemi(fn), 0.002f, 3.0f});
                    const auto base = shade_floor_base(p, light,
                                                       select(shadow, 0.08f, 1.f),
                                                       select(ao_hit, 0.30f, 1.f));
                    const auto refl_raw = dsl::make_float3(rd.x, -rd.y, rd.z);
                    const auto refl_dir = normalize(refl_raw + 0.032f * jitter_hemi(fn));
                    const auto rhit = scene.trace_closest(Ray{po, refl_dir, 0.002f, 24.f});
                    Var rcol = studio_env(refl_dir) * 0.45f;
                    if_(rhit.hit, [&] {
                        const auto rn = hit_normal(rhit);
                        const auto rp = po + refl_dir * rhit.t + 0.002f * rn;
                        const auto r_sh = scene.occluded(Ray{rp, light, 0.002f, 20.f});
                        const auto rr = normalize(refl_dir - 2.f * dot(refl_dir, rn) * rn);
                        rcol = shade_metal(rn, -refl_dir, light, studio_env(rr),
                                           select(r_sh, 0.f, 1.f), 0.8f);
                    });
                    const auto ndotv = saturate(-rd.y);
                    const auto fresnel = 0.24f + 0.42f * pow(1.f - ndotv, 3.f);
                    const auto fade = 1.f / (1.f + (p.x * p.x + p.z * p.z) * 0.012f);
                    color = lerp(studio_env(rd), base + rcol * fresnel, fade);
                });
                sum += color;
            });
            const auto rgb = tone_map(sum / float(spp));
            image.write(pixel, dsl::make_float4(rgb.x, rgb.y, rgb.z, 1.f));
        };
        auto pipeline = require(device.compile(render));
        const FrameSequence frames{argc, argv, "query.ppm"};
        auto out = device.create_buffer<float4>(frames.width * frames.height);
        for (unsigned i = 0; i < frames.count; ++i) {
            // Reuse the mesh and update the top-level instance. Its normals use the same rotation.
            const auto turn = trefoil_turn(frames.phase(i));
            auto &transform = instances.front().object_to_world;
            transform.columns[0] = float4{turn.x(), 0, -turn.y(), 0};
            transform.columns[2] = float4{turn.y(), 0, turn.x(), 0};
            const auto scene = require(rt.create_accel(instances));
            CommandEncoder commands;
            require(commands.dispatch(pipeline(scene, table, out, turn),
                                      DispatchSize::two(frames.width, frames.height)));
            require(require(device.submit(std::move(commands))).wait());
            frames.save(i, require(out.download()));
        }
    });
}
