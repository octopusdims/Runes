#pragma once

#include <runes/graphics.hpp>
#include <cstddef>
#include <array>

namespace runes::examples::workloads {

struct TexturedVertex {
    float2 position;
    float2 uv;
};
inline constexpr std::array<TexturedVertex, 3> textured_vertices{{
    {{-0.8f, -0.8f}, {0.f, 0.f}},
    {{ 0.8f, -0.8f}, {1.f, 0.f}},
    {{ 0.0f,  0.8f}, {0.5f, 1.f}},
}};
inline constexpr std::array<std::uint16_t, 3> triangle_indices{0u, 1u, 2u};

using TexturedVertexInputs = graphics::StageIO<
    graphics::Attribute<"position", float2, 0u>, graphics::Attribute<"uv", float2, 1u>>;
using TexturedVertexOutputs = graphics::StageIO<
    graphics::Position, graphics::Varying<"uv", float2, 0u>>;
using TexturedFragmentInputs = graphics::StageIO<graphics::Varying<"uv", float2, 0u>>;
using TexturedFragmentOutputs = graphics::StageIO<graphics::Color<0u, float4>>;

[[nodiscard]] inline auto make_textured_vertex_shader() {
    return graphics::make_vertex_shader<TexturedVertexInputs, TexturedVertexOutputs>(
        [](graphics::VertexInput<TexturedVertexInputs> input,
           graphics::VertexOutput<TexturedVertexOutputs> output) {
            auto position = input.get<0u>();
            output.position(dsl::make_float4(dsl::extract<0u>(position),
                                              dsl::extract<1u>(position), 0.f, 1.f));
            output.set<0u>(input.get<1u>());
        });
}

[[nodiscard]] inline auto make_textured_fragment_shader(Texture2D<float4> image, Sampler sampler,
                                                         UniformValue<float4> tint) {
    Callable<float4(float2)> sample = [image, sampler, tint](Float2 uv) {
        return image->sample_level(sampler, uv, 0.f) * tint->value();
    };
    return graphics::make_fragment_shader<TexturedFragmentInputs, TexturedFragmentOutputs>(
        [sample](graphics::FragmentInput<TexturedFragmentInputs> input,
                 graphics::FragmentOutput<TexturedFragmentOutputs> output) {
            output.color(sample(input.get<0u>()));
        });
}

[[nodiscard]] inline graphics::VertexLayout textured_vertex_layout() {
    graphics::VertexLayout layout{sizeof(TexturedVertex)};
    layout.attribute<float2>(0u, offsetof(TexturedVertex, position))
          .attribute<float2>(1u, offsetof(TexturedVertex, uv));
    return layout;
}

} // namespace runes::examples::workloads
