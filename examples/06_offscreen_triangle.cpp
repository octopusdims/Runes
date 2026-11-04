#include "common/graphics_workloads.hpp"
#include <runes/runtime/context.hpp>
#ifdef RUNES_EXAMPLE_METAL
#include <runes/backends/metal.hpp>
#endif
#ifdef RUNES_EXAMPLE_VULKAN
#include <runes/backends/vulkan.hpp>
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

int main(int argc, char **argv) {
    Context context;
    std::string_view backend = "vulkan";
#ifdef RUNES_EXAMPLE_VULKAN
    if (!context.register_backend("vulkan", [] { return vulkan::create_device(); })) return 1;
#endif
#ifdef RUNES_EXAMPLE_METAL
    if (!context.register_backend("metal", [] { return metal::create_device(); })) return 1;
    backend = "metal";
#endif
    auto compute = context.create_device(argc > 1 ? argv[1] : backend);
    auto device_result = compute ? graphics::create_device(*compute)
                                 : std::expected<graphics::Device, Error>{std::unexpected(compute.error())};
    if (!device_result) {
        std::cerr << device_result.error().describe() << '\n';
        return 1;
    }
    auto device = std::move(*device_result);

    using namespace runes::examples::workloads;
    // UVs are interpolated between stages. The recorded sample Callable owns
    // the checker texture, sampler, and tint uniform; the draw needs no explicit resources.
    std::array<float4, 64> checker;
    for (std::size_t y = 0; y < 8; ++y) {
        for (std::size_t x = 0; x < 8; ++x) {
            checker[y * 8 + x] = ((x / 2 + y / 2) % 2 == 0)
                ? float4{0.95f, 0.75f, 0.15f, 1.f} : float4{0.08f, 0.25f, 0.75f, 1.f};
        }
    }
    auto texture = device.create_texture2d<float4>(8u, 8u);
    if (auto uploaded = texture.upload(checker); !uploaded) {
        std::cerr << uploaded.error().describe() << '\n'; return 1;
    }
    auto sampler = device.create_sampler();
    auto vertex = make_textured_vertex_shader();
    auto tint = device.create_uniform(float4{1.f, 1.f, 1.f, 1.f});
    auto fragment = make_textured_fragment_shader(texture, sampler, tint);
    auto pipeline = device.compile<TexturedVertex>(vertex, fragment, textured_vertex_layout());
    if (!pipeline) {
        std::cerr << pipeline.error().describe() << '\n'; return 1;
    }
    auto vb = device.create_vertex_buffer<TexturedVertex>(textured_vertices);
    auto ib = device.create_index_buffer<std::uint16_t>(triangle_indices);
    auto target = device.create_render_target(256u, 256u);
    RenderEncoder encoder;
    // Captured texture, sampler, and uniform bindings follow the compiled fragment.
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
    if (!image) { std::cerr << "cannot create triangle.ppm\n"; return 1; }
    image << "P6\n256 256\n255\n";
    for (const auto &pixel : *pixels) {
        for (std::size_t channel = 0; channel < 3u; ++channel) {
            const auto value = static_cast<unsigned char>(
                std::clamp(pixel[channel], 0.0f, 1.0f) * 255.0f);
            image.write(reinterpret_cast<const char *>(&value), 1);
        }
    }
    image.close();
    if (!image) { std::cerr << "cannot write triangle.ppm\n"; return 1; }
    std::cout << "wrote triangle.ppm\n\n--- generated graphics code ---\n"
              << pipeline->generated_source();
}
