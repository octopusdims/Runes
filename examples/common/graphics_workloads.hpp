#pragma once

#include <runes/graphics.hpp>
#include <cstddef>
#include <array>

namespace runes::examples::workloads {

struct TexturedVertex {
    float2 position;
    float2 uv;
};
struct TexturedVaryings {
    float2 uv;
};
} // namespace runes::examples::workloads

RUNES_STRUCT(runes::examples::workloads::TexturedVertex, position, uv);
RUNES_STRUCT(runes::examples::workloads::TexturedVaryings, uv);

namespace runes::examples::workloads {
inline constexpr std::array<TexturedVertex, 3> textured_vertices{{
    {{-0.8f, -0.8f}, {0.f, 0.f}},
    {{ 0.8f, -0.8f}, {1.f, 0.f}},
    {{ 0.0f,  0.8f}, {0.5f, 1.f}},
}};
inline constexpr std::array<std::uint16_t, 3> triangle_indices{0u, 1u, 2u};

[[nodiscard]] inline auto make_textured_vertex_shader() {
    return graphics::vertex_shader<TexturedVertex, TexturedVaryings>([](auto input, auto output) {
        output.position = dsl::make_float4(input.position.x, input.position.y, 0.f, 1.f);
        output.uv = input.uv;
    });
}

[[nodiscard]] inline auto make_textured_fragment_shader(Texture2D<float4> image, Sampler sampler,
                                                        UniformValue<float4> tint) {
    Callable<float4(float2)> sample = [image, sampler, tint](Float2 uv) {
        return image->sample_level(sampler, uv, 0.f) * tint->value();
    };
    return graphics::fragment_shader<TexturedVaryings>([sample](auto input) { return sample(input.uv); });
}

} // namespace runes::examples::workloads
