// Classic smooth-shaded RGB triangle using Runes::Graphics structured shaders.
// Usage: runes-triangle [--backend vulkan|metal] [--width W] [--height H] [--out triangle.ppm]

#include "common/sequence.hpp"
#include <runes/graphics.hpp>
#include <runes/math.hpp>

#include <array>
#include <cstdint>
#include <iostream>

using namespace runes;
using namespace runes::examples;

struct Vertex {
    float3 position;
    float3 color;
};

struct Varyings {
    float3 color;
};

RUNES_STRUCT(Vertex, position, color);
RUNES_STRUCT(Varyings, color);

int main(int argc, char **argv) {
    return run_example([&] {
        const auto backend = parse_backend_arg(argc, argv, default_graphics_backend());
        const auto out_path = parse_value_arg(argc, argv, "--out");
        const auto width = parse_uint_arg(argc, argv, "--width", 640u, 4096u);
        const auto height = parse_uint_arg(argc, argv, "--height", 480u, 4096u);

        auto gpu = create_device_or_skip(backend, /*include_interpreter=*/false);
        auto device = require(graphics::create_device(gpu));

        auto vs = graphics::vertex_shader<Vertex, Varyings>([](auto in, auto out) {
            out.position = dsl::make_float4(in.position.x, in.position.y, in.position.z, 1.f);
            out.color = in.color;
        });

        auto fs = graphics::fragment_shader<Varyings>([](auto in) {
            const auto srgb = pow(max(in.color, dsl::make_float3(1e-5f, 1e-5f, 1e-5f)),
                                  dsl::make_float3(0.4545f, 0.4545f, 0.4545f));
            return dsl::make_float4(srgb.x, srgb.y, srgb.z, 1.f);
        });

        graphics::PipelineDesc desc{};
        desc.depth.enabled = true;
        desc.depth.write_enabled = true;
        desc.depth.compare = graphics::CompareFunction::less;
        auto pipeline = require(device.compile(vs, fs, desc));

        const std::array<Vertex, 3> vertices{{
            {{ 0.00f,  0.68f, 0.5f}, {0.92f, 0.16f, 0.10f}},
            {{-0.64f, -0.58f, 0.5f}, {0.14f, 0.72f, 0.34f}},
            {{ 0.64f, -0.58f, 0.5f}, {0.12f, 0.36f, 0.94f}},
        }};
        const std::array<std::uint16_t, 3> indices{0u, 1u, 2u};

        auto vb = device.create_vertex_buffer<Vertex>(vertices);
        auto ib = device.create_index_buffer<std::uint16_t>(indices);
        auto target = device.create_render_target(width, height);
        auto depth = device.create_depth_target(width, height);

        graphics::RenderPassDesc pass{};
        pass.clear_color = float4{0.08f, 0.085f, 0.095f, 1.f};
        pass.clear_depth = 1.f;

        graphics::RenderEncoder encoder;
        require(encoder.begin_pass(target, pass, &depth));
        require(encoder.draw_indexed(pipeline.bind(vb, ib), 3u));
        require(encoder.end_pass());
        require(require(device.submit(std::move(encoder))).wait());

        const auto pixels = require(target.download());
        if (out_path) write_ppm(*out_path, width, height, pixels);
        std::cout << gpu.name() << ": rendered " << width << 'x' << height << " triangle\n";
    });
}
