#include "common/graphics_workloads.hpp"
#include <runes/runtime/context.hpp>
#ifdef RUNES_EXAMPLE_VULKAN
#include <runes/backends/vulkan.hpp>
#endif
#ifdef RUNES_EXAMPLE_METAL
#include <runes/backends/metal.hpp>
#endif
#include <cmath>
#include <iostream>
#include <stdexcept>

using namespace runes;
using namespace runes::examples::workloads;
template<typename T> T require(std::expected<T, Error> result) {
    if (!result) throw std::runtime_error{result.error().describe()};
    return std::move(*result);
}
void require(std::expected<void, Error> result) {
    if (!result) throw std::runtime_error{result.error().describe()};
}
// One read contract serves both fragment and compute. Access stays explicit.
using Image = ResourceContract<Resource<"image", TextureRead<float4>>>;
using Destination = ResourceContract<Resource<"image", TextureWrite<float4>>>;
int main(int argc, char **argv) {
    Context context;
    std::string_view backend = "vulkan";
#ifdef RUNES_EXAMPLE_VULKAN
    require(context.register_backend("vulkan", [] { return vulkan::create_device(); }));
#endif
#ifdef RUNES_EXAMPLE_METAL
    require(context.register_backend("metal", [] { return metal::create_device(); }));
    backend = "metal";
#endif
    try {
        auto selected = context.create_device(argc > 1 ? argv[1] : backend);
        if (!selected && selected.error().code == ErrorCode::backend_unavailable) return 77;
        auto compute = require(std::move(selected));
        auto graphics = require(graphics::create_device(compute));
        Callable<float4(float4)> shade = [](Float4 color) { return color * float4{0.5f, 0.5f, 0.5f, 0.5f}; };
        auto paint = make_kernel<1, Destination>([&](Resources<Destination> resources) {
            resources.get<"image">().write(dsl::make_uint2(0u, 0u), shade(def(float4{0.8f, 0.4f, 0.2f, 1.f})));
        });
        auto fragment = graphics::make_fragment_shader<TexturedFragmentInputs, TexturedFragmentOutputs, Image>(
            [&](auto, auto output, Resources<Image> resources) {
                output.color(shade(resources.get<"image">().read(dsl::make_uint2(0u, 0u))));
            });
        auto output = compute.create_buffer<float4>(1);
        auto inspect = make_kernel<1, Image>([&](Resources<Image> resources) {
            output->write(0u, resources.get<"image">().read(dsl::make_uint2(16u, 16u)));
        });
        auto producer = require(compute.compile(paint));
        auto raster = require(graphics.compile<TexturedVertex>(make_textured_vertex_shader(), fragment, textured_vertex_layout()));
        auto consumer = require(compute.compile(inspect));
        auto image = compute.create_texture2d<float4>(1, 1);
        auto target = graphics.create_render_target(32, 32);
        auto vertices = graphics.create_vertex_buffer<TexturedVertex>(textured_vertices);
        auto indices = graphics.create_index_buffer<std::uint16_t>(triangle_indices);
        graphics::RenderEncoder render;
        require(render.begin_pass(target));
        require(render.draw_indexed(raster.bind(vertices, indices, ResourceSet<EmptyResources>{},
            bind_resources<Image>(bind<"image">(image))), 3));
        require(render.end_pass());
        CommandEncoder commands;
        require(commands.dispatch(producer(bind_resources<Destination>(bind<"image">(image))), 1, 1));
        require(graphics.append(commands, std::move(render)));
        require(commands.dispatch(consumer(bind_resources<Image>(bind<"image">(target.texture()))), 1, 1));
        auto readback = require(commands.download(output));
        require(require(compute.submit(std::move(commands))).wait());
        auto pixel = require(readback.wait()).front();
        const float4 expected{0.2f, 0.1f, 0.05f, 0.25f};
        for (unsigned i = 0; i < 4; ++i)
            if (std::abs(pixel[i] - expected[i]) > 0.001f)
                throw std::runtime_error{"shared compute/raster result differs"};
        std::cout << "compute -> raster -> compute: shared contracts and Callable verified\n";
    } catch (const std::exception &e) { std::cerr << e.what() << '\n'; return 1; }
}
