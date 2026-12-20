// Rasterize the exact geometry, camera, and studio floor used by ray_queries.cpp.
#include "common/sequence.hpp"
#include "scene.hpp"
#include <runes/graphics.hpp>

using namespace runes;
using namespace runes::examples;
using namespace runes::examples::trefoil_studio;

struct Vertex { float3 position, normal; float is_floor; };
struct Varyings { float3 world_pos, normal; float is_floor; };
RUNES_STRUCT(Vertex, position, normal, is_floor);
RUNES_STRUCT(Varyings, world_pos, normal, is_floor);

int main(int argc, char **argv) {
    return run_example([&] {
        auto gpu = create_device_or_skip(parse_backend_arg(argc, argv, default_graphics_backend()), false);
        auto device = require(graphics::create_device(gpu));
        const Trefoil knot;
        std::vector<Vertex> vertices;
        for (unsigned i = 0; i < knot.points.size(); ++i)
            vertices.push_back({knot.points[i], knot.normals[i], 0.f});
        std::vector<unsigned> indices;
        for (auto tri : knot.triangles) indices.insert(indices.end(), tri.begin(), tri.end());

        // Static studio floor plane (no shadows or reflections in the raster pass).
        const unsigned f0 = static_cast<unsigned>(vertices.size());
        const float half = 45.f;
        const float3 fn{0.f, -1.f, 0.f};
        vertices.push_back({{-half, floor_y, -half}, fn, 1.f});
        vertices.push_back({{ half, floor_y, -half}, fn, 1.f});
        vertices.push_back({{ half, floor_y,  half}, fn, 1.f});
        vertices.push_back({{-half, floor_y,  half}, fn, 1.f});
        for (unsigned idx : {f0, f0 + 1u, f0 + 2u, f0, f0 + 2u, f0 + 3u}) indices.push_back(idx);

        // Far studio backdrop quad matching studio_env(rd) in the ray-query pass.
        const unsigned b0 = static_cast<unsigned>(vertices.size());
        const float d = 52.f;
        const float bx = d * tan_half_fov_x * 1.2f, by = d * tan_half_fov_y * 1.2f;
        auto sky_pt = [&](float sx, float sy) {
            return cam_eye + cam_forward * d + cam_right * (sx * bx) + cam_down * (sy * by);
        };
        const float3 bn{0.f, 0.f, 1.f};
        vertices.push_back({sky_pt(-1.f, -1.f), bn, 2.f});
        vertices.push_back({sky_pt( 1.f, -1.f), bn, 2.f});
        vertices.push_back({sky_pt( 1.f,  1.f), bn, 2.f});
        vertices.push_back({sky_pt(-1.f,  1.f), bn, 2.f});
        for (unsigned idx : {b0, b0 + 1u, b0 + 2u, b0, b0 + 2u, b0 + 3u}) indices.push_back(idx);

        auto vb = device.create_vertex_buffer<Vertex>(vertices);
        auto ib = device.create_index_buffer<unsigned>(indices);

        auto rotation = gpu.create_uniform(trefoil_turn(0.f));
        auto vs = graphics::vertex_shader<Vertex, Varyings>([rotation](auto in, auto out) {
            const auto turn = rotation->value();
            const auto is_fl = in.is_floor > 0.5f;
            const auto p = select(is_fl, in.position, turn_y(in.position, turn));
            const auto n = select(is_fl, in.normal, turn_y(in.normal, turn));
            const auto rel = p - cam_eye;
            const auto cx = dot(rel, cam_right);
            const auto cy = dot(rel, cam_down);
            const auto cz = dot(rel, cam_forward);
            out.position = dsl::make_float4(cx / tan_half_fov_x, -cy / tan_half_fov_y,
                                            (cz - cam_near) * (cam_far / (cam_far - cam_near)), cz);
            out.world_pos = p;
            out.normal = n;
            out.is_floor = in.is_floor;
        });
        auto fs = graphics::fragment_shader<Varyings>([](auto in) {
            const auto n = normalize(in.normal);
            const auto rd = normalize(in.world_pos - cam_eye);
            const auto light = normalize(dsl::make_float3(-0.62f, -0.64f, 0.45f));
            const auto refl = normalize(rd - 2.f * dot(rd, n) * n);
            const auto metal = shade_metal(n, -rd, light, studio_env(refl), 1.f, 1.f);
            const auto base = shade_floor_base(in.world_pos, light, 1.f, 1.f);
            const auto fade = 1.f / (1.f + (in.world_pos.x * in.world_pos.x + in.world_pos.z * in.world_pos.z) * 0.012f);
            const auto floor_col = lerp(studio_env(rd), base + studio_env(refl) * 0.14f, fade);
            const auto color = select(in.is_floor > 1.5f, studio_env(rd),
                                      select(in.is_floor > 0.5f, floor_col, metal));
            const auto rgb = tone_map(color);
            return dsl::make_float4(rgb.x, rgb.y, rgb.z, 1.f);
        });
        graphics::PipelineDesc desc{};
        desc.depth.enabled = true;
        desc.depth.write_enabled = true;
        desc.depth.compare = graphics::CompareFunction::less;
        auto pipeline = require(device.compile(vs, fs, desc));
        const FrameSequence frames{argc, argv, "knot.ppm"};
        auto target = device.create_render_target(frames.width, frames.height);
        auto depth = device.create_depth_target(frames.width, frames.height);
        graphics::RenderPassDesc pass{};
        pass.clear_color = float4{.148f, .152f, .165f, 1.f};
        pass.clear_depth = 1.f;
        for (unsigned i = 0; i < frames.count; ++i) {
            require(rotation.update(trefoil_turn(frames.phase(i))));
            graphics::RenderEncoder encoder;
            require(encoder.begin_pass(target, pass, &depth));
            require(encoder.draw_indexed(pipeline.bind(vb, ib), static_cast<unsigned>(indices.size())));
            require(encoder.end_pass());
            require(require(device.submit(std::move(encoder))).wait());
            frames.save(i, require(target.download()));
        }
    });
}
