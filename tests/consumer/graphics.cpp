#if defined(RUNES_CONSUMER_METAL)
#include <runes/backends/metal.hpp>
#elif defined(RUNES_CONSUMER_VULKAN)
#include <runes/backends/vulkan.hpp>
#endif
#include <runes/graphics.hpp>

#include <cstddef>

using namespace runes;
using namespace runes::graphics;

namespace {
struct Vertex { float2 position; };
using VIn = StageIO<Attribute<"position", float2, 0u>>;
using VOut = StageIO<Position>;
using FOut = StageIO<Color<0u, float4>>;
} // namespace

int main() {
    auto vertex = make_vertex_shader<VIn, VOut>(
        [](VertexInput<VIn> input, VertexOutput<VOut> output) {
            const auto position = input.get<0u>();
            output.position(dsl::make_float4(dsl::extract<0u>(position),
                                             dsl::extract<1u>(position),
                                             0.0f, 1.0f));
        });
    auto fragment = make_fragment_shader<EmptyIO, FOut>(
        [](FragmentInput<EmptyIO>, FragmentOutput<FOut> output) {
            output.color(float4{0.2f, 0.4f, 0.8f, 1.0f});
        });
#if defined(RUNES_CONSUMER_METAL)
    auto compute = metal::create_device();
#elif defined(RUNES_CONSUMER_VULKAN)
    auto compute = vulkan::create_device();
#else
    return 77;
#endif
#if defined(RUNES_CONSUMER_METAL) || defined(RUNES_CONSUMER_VULKAN)
    if (!compute) return 77;
    auto device = graphics::create_device(*compute);
    if (!device) { return 77; }
    VertexLayout layout{sizeof(Vertex)};
    layout.attribute<float2>(0u, offsetof(Vertex, position));
    auto pipeline = device->compile<Vertex>(vertex, fragment, layout);
    return pipeline ? 0 : 1;
#endif
}
