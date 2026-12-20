// Single-submission compute -> raster -> compute pipeline sharing GPU textures
// and a Callable across stages without host round-trips.
// Pass 1 (compute): synthesize a procedural domain-warped texture.
// Pass 2 (raster):  draw a lit 3D card sampling that texture.
// Pass 3 (compute): apply radial vignette and ACES filmic tone mapping.
// Usage: runes-compute-interop [--backend vulkan|metal] [--out interop.ppm]

#include "common/sequence.hpp"
#include <runes/graphics.hpp>
#include <runes/math.hpp>

#include <array>
#include <cstdint>
#include <iostream>

using namespace runes;
using namespace runes::examples;

struct CardVertex {
    float3 position;
    float2 uv;
};

struct CardVaryings {
    float2 uv;
};

RUNES_STRUCT(CardVertex, position, uv);
RUNES_STRUCT(CardVaryings, uv);

using ImageRead = ResourceContract<Resource<"image", TextureRead<float4>>>;
using ImageWrite = ResourceContract<Resource<"image", TextureWrite<float4>>>;
using PostResources = ResourceContract<
    Resource<"src", TextureRead<float4>>,
    Resource<"dst", TextureWrite<float4>>>;

int main(int argc, char **argv) {
    return run_example([&] {
        const auto backend = parse_backend_arg(argc, argv, default_graphics_backend());
        const auto out_path = parse_value_arg(argc, argv, "--out");
        const auto width = parse_uint_arg(argc, argv, "--width", 640u, 4096u);
        const auto height = parse_uint_arg(argc, argv, "--height", 480u, 4096u);
        constexpr std::uint32_t tex_size = 256u;

        auto gpu = create_device_or_skip(backend, /*include_interpreter=*/false);
        auto graphics = require(graphics::create_device(gpu));

        // Shared Callable reused across compute stages.
        Callable<float3(float3)> aces_srgb = [](Float3 lin) {
            const auto x = lin * 0.95f;
            const auto m = saturate((x * (2.51f * x + 0.03f)) / (x * (2.43f * x + 0.59f) + 0.14f));
            return pow(max(m, dsl::make_float3(1e-5f, 1e-5f, 1e-5f)),
                       dsl::make_float3(0.4545f, 0.4545f, 0.4545f));
        };

        // Pass 1 (compute): procedural swirling amber/cobalt marble texture.
        auto make_texture = make_kernel<2, ImageWrite>([](Resources<ImageWrite> res) {
            set_block_size(8, 8);
            const auto p = dispatch_id().xy();
            auto img = res.get<"image">();
            const auto extent = img.size();
            if_(all(p.x < extent.x, p.y < extent.y), [&] {
                const auto u = (cast<float>(p.x) + 0.5f) / cast<float>(extent.x) * 2.f - 1.f;
                const auto v = (cast<float>(p.y) + 0.5f) / cast<float>(extent.y) * 2.f - 1.f;
                const auto wx = u + 0.42f * sin(3.1f * v + sin(2.4f * u));
                const auto wy = v + 0.42f * cos(2.9f * u - sin(2.6f * v));
                const auto band = 0.5f + 0.5f * sin(5.5f * wx + 4.2f * wy + 2.f * sin(3.f * length(dsl::make_float2(wx, wy))));
                const auto deep = dsl::make_float3(0.05f, 0.14f, 0.24f);
                const auto warm = dsl::make_float3(1.15f, 0.54f, 0.18f);
                const auto col = lerp(deep, warm, band * band);
                img.write(p, dsl::make_float4(col.x, col.y, col.z, 1.f));
            });
        });

        // Pass 2 (raster): draw a tilted studio card sampling the compute texture.
        auto vs = graphics::vertex_shader<CardVertex, CardVaryings>([](auto in, auto out) {
            out.position = dsl::make_float4(in.position.x, in.position.y, in.position.z, 1.f);
            out.uv = in.uv;
        });
        auto sampler = graphics.create_sampler();
        auto fs = graphics::fragment_shader<CardVaryings, ImageRead>(
            [sampler](auto in, Resources<ImageRead> res) {
                const auto texel = res.get<"image">().sample_level(sampler, in.uv, 0.f);
                const auto sheen = 0.88f + 0.28f * saturate(1.f - length(in.uv - dsl::make_float2(0.32f, 0.30f)));
                return dsl::make_float4(texel.x * sheen, texel.y * sheen, texel.z * sheen, 1.f);
            });

        // Pass 3 (compute): radial vignette + ACES filmic tone map into final texture.
        auto post = make_kernel<2, PostResources>([aces_srgb](Resources<PostResources> res) {
            set_block_size(8, 8);
            const auto p = dispatch_id().xy();
            const auto src = res.get<"src">();
            auto dst = res.get<"dst">();
            const auto extent = dst.size();
            if_(all(p.x < extent.x, p.y < extent.y), [&] {
                const auto lin = src.read(p).xyz();
                const auto nx = (cast<float>(p.x) + 0.5f) / cast<float>(extent.x) * 2.f - 1.f;
                const auto ny = (cast<float>(p.y) + 0.5f) / cast<float>(extent.y) * 2.f - 1.f;
                const auto vig = saturate(1.f - 0.30f * (nx * nx + ny * ny));
                const auto rgb = aces_srgb(lin * vig);
                dst.write(p, dsl::make_float4(rgb.x, rgb.y, rgb.z, 1.f));
            });
        });

        auto tex_pipe = require(gpu.compile(make_texture));
        auto raster_pipe = require(graphics.compile(vs, fs));
        auto post_pipe = require(gpu.compile(post));

        auto proc_tex = gpu.create_texture2d<float4>(tex_size, tex_size);
        auto target = graphics.create_render_target(width, height);
        auto final_tex = gpu.create_texture2d<float4>(width, height);

        // Tilted card quad in NDC.
        const std::array<CardVertex, 4> vertices{{
            {{-0.52f, -0.68f, 0.5f}, {0.f, 1.f}},
            {{ 0.62f, -0.52f, 0.5f}, {1.f, 1.f}},
            {{ 0.52f,  0.68f, 0.5f}, {1.f, 0.f}},
            {{-0.62f,  0.52f, 0.5f}, {0.f, 0.f}},
        }};
        const std::array<std::uint16_t, 6> indices{0u, 1u, 2u, 0u, 2u, 3u};
        auto vb = graphics.create_vertex_buffer<CardVertex>(vertices);
        auto ib = graphics.create_index_buffer<std::uint16_t>(indices);

        graphics::RenderPassDesc pass{};
        pass.clear_color = float4{0.025f, 0.028f, 0.036f, 1.f};

        graphics::RenderEncoder render;
        require(render.begin_pass(target, pass));
        require(render.draw_indexed(
            raster_pipe.bind(vb, ib, ResourceSet<EmptyResources>{},
                             bind_resources<ImageRead>(bind<"image">(proc_tex))),
            6u));
        require(render.end_pass());

        CommandEncoder commands;
        require(commands.dispatch(
            tex_pipe(bind_resources<ImageWrite>(bind<"image">(proc_tex))),
            DispatchSize::two(tex_size, tex_size)));
        require(graphics.append(commands, std::move(render)));
        require(commands.dispatch(
            post_pipe(bind_resources<PostResources>(
                bind<"src">(target.texture()), bind<"dst">(final_tex))),
            DispatchSize::two(width, height)));
        require(require(gpu.submit(std::move(commands))).wait());

        const auto pixels = require(final_tex.download());
        if (out_path) write_ppm(*out_path, width, height, pixels);
        std::cout << gpu.name() << ": compute -> raster -> compute rendered "
                  << width << 'x' << height << '\n';
    });
}
