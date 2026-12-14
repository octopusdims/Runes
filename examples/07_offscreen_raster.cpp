// 07_offscreen_raster.cpp
// Structured Runes 0.3 raster pipeline: `RUNES_STRUCT` vertex/varying records,
// `graphics::vertex_shader` and `graphics::fragment_shader`, depth testing with
// `DepthTarget`, textured sampling, and optional PPM output (`--out path.ppm`).
//
// Usage: runes-offscreen-raster [--backend vulkan|metal] [--out raster.ppm]

#include "common/example_helpers.hpp"
#include <runes/graphics.hpp>

#include <array>
#include <cstdint>
#include <iostream>

using namespace runes;
using namespace runes::examples;

struct DepthVertex {
    float3 position;
    float2 uv;
    float3 tint;
};

struct DepthVaryings {
    float2 uv;
    float3 tint;
};

RUNES_STRUCT(DepthVertex, position, uv, tint);
RUNES_STRUCT(DepthVaryings, uv, tint);

int main(int argc, char **argv) {
    return run_example([&] {
        const auto backend = parse_backend_arg(argc, argv, default_graphics_backend());
        const auto out_path = parse_value_arg(argc, argv, "--out");

        auto compute = create_device_or_skip(backend, /*include_interpreter=*/false);
        auto device = require(graphics::create_device(compute));

        // 8x8 gold/blue checkerboard texture sampled in the fragment shader.
        std::array<float4, 64> checker{};
        for (std::uint32_t y = 0; y < 8u; ++y) {
            for (std::uint32_t x = 0; x < 8u; ++x) {
                const bool gold = ((x / 2u + y / 2u) % 2u) == 0u;
                checker[y * 8u + x] = gold ? float4{0.95f, 0.75f, 0.15f, 1.f}
                                           : float4{0.10f, 0.30f, 0.80f, 1.f};
            }
        }
        auto texture = device.create_texture2d<float4>(8u, 8u);
        require(texture.upload(checker));
        auto sampler = device.create_sampler();

        auto vs = graphics::vertex_shader<DepthVertex, DepthVaryings>([](auto in, auto out) {
            out.position = dsl::make_float4(in.position.x, in.position.y, in.position.z, 1.f);
            out.uv = in.uv;
            out.tint = in.tint;
        });

        auto fs = graphics::fragment_shader<DepthVaryings>([texture, sampler](auto in) {
            const auto texel = texture->sample_level(sampler, in.uv, 0.f);
            return dsl::make_float4(texel.x * in.tint.x, texel.y * in.tint.y, texel.z * in.tint.z, 1.f);
        });

        graphics::PipelineDesc desc{};
        desc.depth.enabled = true;
        desc.depth.write_enabled = true;
        desc.depth.compare = graphics::CompareFunction::less;

        auto pipeline = require(device.compile(vs, fs, desc));

        // Draw the closer green-tinted triangle FIRST (z = 0.25), then a larger
        // white-tinted background triangle SECOND (z = 0.75). With depth testing
        // enabled, the center pixel must keep the closer triangle.
        const std::array<DepthVertex, 6> vertices{{
            // Front triangle (z = 0.25, covers center, tinted pure green-ish via (0, 1, 0))
            {{-0.45f, -0.45f, 0.25f}, {0.1f, 0.1f}, {0.f, 1.f, 0.f}},
            {{ 0.45f, -0.45f, 0.25f}, {0.1f, 0.1f}, {0.f, 1.f, 0.f}},
            {{ 0.00f,  0.45f, 0.25f}, {0.1f, 0.1f}, {0.f, 1.f, 0.f}},
            // Back triangle (z = 0.75, covers wider area, full white tint)
            {{-0.85f, -0.85f, 0.75f}, {0.f, 0.f}, {1.f, 1.f, 1.f}},
            {{ 0.85f, -0.85f, 0.75f}, {1.f, 0.f}, {1.f, 1.f, 1.f}},
            {{ 0.00f,  0.85f, 0.75f}, {0.5f, 1.f}, {1.f, 1.f, 1.f}},
        }};
        const std::array<std::uint16_t, 6> indices{0u, 1u, 2u, 3u, 4u, 5u};

        auto vb = device.create_vertex_buffer<DepthVertex>(vertices);
        auto ib = device.create_index_buffer<std::uint16_t>(indices);
        constexpr std::uint32_t width = 128u, height = 128u;
        auto target = device.create_render_target(width, height);
        auto depth = device.create_depth_target(width, height);

        graphics::RenderEncoder encoder;
        graphics::RenderPassDesc pass{};
        pass.clear_color = float4{0.05f, 0.05f, 0.08f, 1.f};
        pass.clear_depth = 1.f;
        require(encoder.begin_pass(target, pass, &depth));
        require(encoder.draw_indexed(pipeline.bind(vb, ib), 6u));
        require(encoder.end_pass());

        require(require(device.submit(std::move(encoder))).wait());
        const auto pixels = require(target.download());

        // Center pixel must show front triangle (red = 0, green = 0.75, blue = 0).
        const auto &center = pixels[(height / 2u) * width + (width / 2u)];
        check_near(center.x(), 0.0f, 0.02f, "center front red");
        check_near(center.y(), 0.75f, 0.02f, "center front green");
        check_near(center.z(), 0.0f, 0.02f, "center front blue");

        // Corner pixel outside both triangles must show the clear color.
        const auto &corner = pixels[0];
        check_near(corner.x(), 0.05f, 0.02f, "clear red");

        if (out_path) {
            write_ppm(*out_path, width, height, pixels);
        }
        std::cout << device.name() << ": verified textured raster + depth test (" << width << 'x'
                  << height << ")\n";
    });
}
