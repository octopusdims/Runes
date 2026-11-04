#include <runes/codegen/msl_graphics.hpp>
#include <runes/graphics.hpp>

int main() {
    using namespace runes;
    using namespace runes::graphics;
    auto vertex = make_vertex_shader<EmptyIO, StageIO<Position>>(
        [](VertexInput<EmptyIO>, VertexOutput<StageIO<Position>> output) {
            output.position(float4{0.f, 0.f, 0.f, 1.f});
        });
    auto fragment = make_fragment_shader<EmptyIO, StageIO<Color<0u, float4>>>(
        [](FragmentInput<EmptyIO>, FragmentOutput<StageIO<Color<0u, float4>>> output) {
            output.color(float4{1.f, 0.f, 0.f, 1.f});
        });
    const auto result =
        codegen::compile_graphics_msl(vertex.ir_function(), fragment.ir_function(), VertexLayout{sizeof(float4)});
    return !result || result->source.empty();
}
