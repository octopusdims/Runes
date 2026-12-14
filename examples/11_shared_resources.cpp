// 11_shared_resources.cpp
// Single-submission compute -> raster -> compute interop sharing a `Callable`
// and named `ResourceContract`s across compute and fragment stages without host
// round-trips.
//
// Usage: runes-shared-resources [--backend vulkan|metal]

#include "common/example_helpers.hpp"
#include "common/graphics_workloads.hpp"

#include <array>
#include <cstdint>
#include <iostream>

using namespace runes;
using namespace runes::examples;
using namespace runes::examples::workloads;

// Shared resource contracts keep texture read/write access explicit across stages.
using ImageRead = ResourceContract<Resource<"image", TextureRead<float4>>>;
using ImageWrite = ResourceContract<Resource<"image", TextureWrite<float4>>>;

int main(int argc, char **argv) {
    return run_example([&] {
        const auto backend = parse_backend_arg(argc, argv, default_graphics_backend());
        auto compute = create_device_or_skip(backend, /*include_interpreter=*/false);
        auto graphics = require(graphics::create_device(compute));

        constexpr std::uint32_t tex_size = 64u;
        constexpr std::uint32_t target_size = 64u;

        // One Callable shared by both the compute producer and the raster fragment shader.
        Callable<float4(float4)> attenuate = [](Float4 color) {
            return color * 0.5f;
        };

        // Pass 1 (compute): write a uniform attenuated color into a 64x64 texture.
        auto paint = make_kernel<2, ImageWrite>([attenuate](Resources<ImageWrite> res) {
            const auto p = dispatch_id().xy();
            auto image = res.get<"image">();
            const auto extent = image.size();
            if_(all(p.x < extent.x, p.y < extent.y), [&] {
                image.write(p, attenuate(float4{0.8f, 0.4f, 0.2f, 1.f}));
            });
        });

        // Pass 2 (raster): sample the compute-authored texture and attenuate again.
        auto fragment = graphics::fragment_shader<TexturedVaryings, ImageRead>(
            [attenuate](auto in, Resources<ImageRead> res) {
                const auto x = cast<std::uint32_t>(clamp(in.uv.x * 63.f, 0.f, 63.f));
                const auto y = cast<std::uint32_t>(clamp(in.uv.y * 63.f, 0.f, 63.f));
                return attenuate(res.get<"image">().read(dsl::make_uint2(x, y)));
            });

        // Pass 3 (compute): sample four interior pixels from the raster target.
        auto probes = compute.create_buffer<float4>(4u);
        auto inspect = make_kernel<1, ImageRead>([probes](Resources<ImageRead> res) {
            const auto i = dispatch_id().x;
            const auto image = res.get<"image">();
            // Sample near the center of the triangle at four offsets.
            const auto px = 28u + i * 2u;
            probes->write(i, image.read(dsl::make_uint2(px, 32u)));
        });

        auto producer = require(compute.compile(paint));
        auto raster = require(graphics.compile(make_textured_vertex_shader(), fragment));
        auto consumer = require(compute.compile(inspect));

        auto shared_tex = compute.create_texture2d<float4>(tex_size, tex_size);
        auto target = graphics.create_render_target(target_size, target_size);
        auto vertices = graphics.create_vertex_buffer<TexturedVertex>(textured_vertices);
        auto indices = graphics.create_index_buffer<std::uint16_t>(triangle_indices);

        graphics::RenderEncoder render;
        require(render.begin_pass(target));
        require(render.draw_indexed(
            raster.bind(vertices, indices, ResourceSet<EmptyResources>{},
                        bind_resources<ImageRead>(bind<"image">(shared_tex))),
            3u));
        require(render.end_pass());

        // Append the render pass between the two compute dispatches in one submission.
        CommandEncoder commands;
        require(commands.dispatch(
            producer(bind_resources<ImageWrite>(bind<"image">(shared_tex))),
            DispatchSize::two(tex_size, tex_size)));
        require(graphics.append(commands, std::move(render)));
        require(commands.dispatch(
            consumer(bind_resources<ImageRead>(bind<"image">(target.texture()))), 4u));

        auto readback = require(commands.download(probes));
        require(require(compute.submit(std::move(commands))).wait());

        const auto sampled = require(readback.wait());
        const float4 expected{0.2f, 0.1f, 0.05f, 0.25f};
        for (const auto &pixel : sampled) {
            for (unsigned c = 0; c < 4; ++c) {
                check_near(pixel[c], expected[c], 1e-3f, "shared compute/raster pixel");
            }
        }
        std::cout << compute.name() << ": compute -> raster -> compute verified ("
                  << sampled.size() << " probes)\n";
    });
}
