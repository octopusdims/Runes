#include <runes/graphics.hpp>
#ifdef RUNES_EXAMPLE_VULKAN
#include <runes/vulkan.hpp>
#endif

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <span>

using namespace runes;
using namespace runes::graphics;

struct Vertex {
    float2 position;
    float4 color;
};

using VIn = StageIO<Attribute<"position", float2, 0u>,
                    Attribute<"color", float4, 1u>>;
using VOut = StageIO<Position, Varying<"color", float4, 0u>>;
using FIn = StageIO<Varying<"color", float4, 0u>>;
using FOut = StageIO<Color<0u, float4>>;

int main(int argc, char **argv) {
    auto device_result = graphics::create_device();
#ifdef RUNES_EXAMPLE_VULKAN
    if (argc > 1 && std::string_view{argv[1]} == "vulkan") {
        auto compute = vulkan::create_device();
        device_result = compute ? graphics::create_device(*compute) : std::expected<graphics::Device, Error>{std::unexpected(compute.error())};
    }
#endif
    if (!device_result) {
        std::cerr << device_result.error().describe() << '\n';
        return 1;
    }
    auto device = std::move(*device_result);

    // Record once; the function retains this uniform's allocation.
    const auto tint = device.create_uniform<float4>(float4{1.0f, 1.0f, 1.0f, 1.0f});
    Callable<float4(float4)> tint_color = [tint](Float4 color) {
        return color * tint->value();
    };
    auto vertex = make_vertex_shader<VIn, VOut>(
        [](VertexInput<VIn> input, VertexOutput<VOut> output) {
            const auto p = input.get<0u>();
            output.position(dsl::make_float4(dsl::extract<0u>(p),
                                             dsl::extract<1u>(p), 0.0f, 1.0f));
            output.set<0u>(input.get<1u>());
        });
    auto fragment = make_fragment_shader<FIn, FOut>(
        [tint_color](FragmentInput<FIn> input, FragmentOutput<FOut> output) {
            output.color(tint_color(input.get<0u>()));
        });
    VertexLayout layout{sizeof(Vertex)};
    layout.attribute<float2>(0u, offsetof(Vertex, position))
          .attribute<float4>(1u, offsetof(Vertex, color));
    auto pipeline = device.compile<Vertex>(vertex, fragment, layout);
    if (!pipeline) {
        std::cerr << pipeline.error().describe() << '\n';
        return 1;
    }

    const std::array<Vertex, 3> vertices{
        Vertex{{-0.8f, -0.8f}, {1, 0, 0, 1}},
        Vertex{{ 0.8f, -0.8f}, {0, 1, 0, 1}},
        Vertex{{ 0.0f,  0.8f}, {0, 0, 1, 1}},
    };
    const std::array<std::uint16_t, 3> indices{0u, 1u, 2u};
    auto vb = device.create_vertex_buffer<Vertex>(std::span{vertices});
    auto ib = device.create_index_buffer<std::uint16_t>(std::span{indices});
    auto target = device.create_render_target(256u, 256u);
    RenderEncoder encoder;
    // The fragment's captured uniform is bound automatically with the draw.
    if (!encoder.begin_pass(target) ||
        !encoder.draw_indexed(pipeline->bind(vb, ib), 3u) ||
        !encoder.end_pass()) {
        return 1;
    }
    auto submission = device.submit(std::move(encoder));
    if (!submission || !submission->wait()) { return 1; }
    auto pixels = target.download();
    if (!pixels) { return 1; }

    std::ofstream image{"triangle.ppm", std::ios::binary};
    image << "P6\n256 256\n255\n";
    for (const auto &pixel : *pixels) {
        for (std::size_t channel = 0; channel < 3u; ++channel) {
            const auto value = static_cast<unsigned char>(
                std::clamp(pixel[channel], 0.0f, 1.0f) * 255.0f);
            image.write(reinterpret_cast<const char *>(&value), 1);
        }
    }
    std::cout << "wrote triangle.ppm\n\n--- generated graphics code ---\n"
              << pipeline->generated_source();
}
