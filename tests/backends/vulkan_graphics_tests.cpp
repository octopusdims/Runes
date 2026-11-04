#include "../common/backend_device.hpp"
#include <runes/graphics.hpp>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>

using namespace runes;
using namespace runes::graphics;
namespace {
template <class T> T require(std::expected<T, Error> r) {
    if (!r)
        throw std::runtime_error{r.error().describe() + '\n' + r.error().generated_source};
    return std::move(*r);
}
void require(std::expected<void, Error> r) {
    if (!r)
        throw std::runtime_error{r.error().describe()};
}
void check(bool ok, const char *message) {
    if (!ok)
        throw std::runtime_error{message};
}
bool close(float4 a, float4 b) {
    for (unsigned i = 0; i < 4; ++i)
        if (!std::isfinite(a[i]) || !std::isfinite(b[i]) || std::abs(a[i] - b[i]) > .001f)
            return false;
    return true;
}
struct Vertex {
    float4 position;
    float3x3 transform;
    float4 color;
};
using Input = StageIO<Attribute<"position", float4, 0>, Attribute<"transform", float3x3, 1>,
                      Attribute<"color", float4, 2>>;
using Output = StageIO<Position, Varying<"matrix", float3x3, 0>, Varying<"color", float4, 1>,
                       Varying<"flag", bool, 2>, Varying<"instance", std::uint32_t, 3>>;
using Varyings = StageIO<Varying<"matrix", float3x3, 0>, Varying<"color", float4, 1>,
                         Varying<"flag", bool, 2>, Varying<"instance", std::uint32_t, 3>>;
using Colors = StageIO<Color<0, float4>>;
} // namespace
int main() {
    try {
        check(close(float4{}, float4{.001f, 0, 0, 0}), "color tolerance boundary rejected");
        check(!close(float4{}, float4{.002f, 0, 0, 0}), "color mismatch accepted");
        for (float invalid : {std::numeric_limits<float>::quiet_NaN(),
                              std::numeric_limits<float>::infinity(),
                              -std::numeric_limits<float>::infinity()}) {
            for (unsigned channel = 0; channel < 4; ++channel) {
                float4 value{};
                value[channel] = invalid;
                check(!close(value, float4{}) && !close(float4{}, value) && !close(value, value),
                      "non-finite color accepted by comparison");
            }
        }
        auto selected = tests::create_device("--vulkan");
        if (!selected) {
            std::cerr << selected.error().describe();
            return selected.error().code == ErrorCode::backend_unavailable ? 77 : 1;
        }
        auto device = require(graphics::create_device(*selected));
        auto vertex = make_vertex_shader<Input, Output>([](VertexInput<Input> in, VertexOutput<Output> out) {
            out.position(in.get<0>());
            out.set<0>(in.get<1>());
            out.set<1>(in.get<2>());
            out.set<2>(def(true));
            out.set<3>(in.instance_id());
        });
        auto fragment = make_fragment_shader<Varyings, Colors>(
            [](FragmentInput<Varyings> in, FragmentOutput<Colors> out) {
                auto scale = extract<1>(extract<1>(in.get<0>()));
                if_else(
                    in.get<2>() & (in.get<3>() == 0u),
                    [&] { out.color(in.get<1>() * dsl::make_float4(scale, scale, scale, scale)); },
                    [&] { out.color(float4{0, 0, 1, 1}); });
            });
        VertexLayout layout{sizeof(Vertex)};
        layout.attribute<float4>(0, offsetof(Vertex, position))
            .attribute<float3x3>(1, offsetof(Vertex, transform))
            .attribute<float4>(2, offsetof(Vertex, color));
        auto ordinary = require(device.compile<Vertex>(vertex, fragment, layout));
        auto blend = require(device.compile<Vertex>(vertex, fragment, layout, {.blend = {.enabled = true}}));
        auto depth_pipeline =
            require(device.compile<Vertex>(vertex, fragment, layout, {.depth = {.enabled = true}}));
        auto back = require(device.compile<Vertex>(vertex, fragment, layout, {.cull = CullMode::back}));
        auto front = require(device.compile<Vertex>(vertex, fragment, layout, {.cull = CullMode::front}));
        auto make_vertices = [&](float z, float4 color) {
            float3x3 identity{{float3{1, 0, 0}, float3{0, 1, 0}, float3{0, 0, 1}}};
            std::array<Vertex, 3> values{{{{-1, -1, z, 1}, identity, color},
                                          {{3, -1, z, 1}, identity, color},
                                          {{-1, 3, z, 1}, identity, color}}};
            return device.create_vertex_buffer<Vertex>(values);
        };
        auto red = make_vertices(.2f, {1, 0, 0, 1});
        auto green = make_vertices(.8f, {0, 1, 0, 1});
        auto transparent = make_vertices(.2f, {1, 0, 0, .5f});
        const std::array<std::uint16_t, 3> indices{0, 1, 2};
        auto index_buffer = device.create_index_buffer<std::uint16_t>(indices);
        auto target = device.create_render_target(32, 32);
        auto depth = device.create_depth_target(32, 32);
        auto submit = [&](RenderEncoder commands) {
            require(require(device.submit(std::move(commands))).wait());
        };
        auto center = [&] { return require(target.download())[16 * 32 + 16]; };

        RenderEncoder z;
        require(z.begin_pass(target, {}, &depth));
        require(z.draw_indexed(depth_pipeline.bind(red, index_buffer), 3));
        require(z.draw_indexed(depth_pipeline.bind(green, index_buffer), 3));
        require(z.end_pass());
        submit(std::move(z));
        check(close(center(), {1, 0, 0, 1}), "depth rejection or matrix vertex/varying layout failed");
        RenderEncoder unused_depth;
        require(unused_depth.begin_pass(target, {}, &depth));
        require(unused_depth.draw_indexed(ordinary.bind(red, index_buffer), 3));
        require(unused_depth.end_pass());
        submit(std::move(unused_depth));
        check(close(center(), {1, 0, 0, 1}), "optional depth attachment without depth testing failed");

        RenderEncoder alpha;
        require(alpha.begin_pass(target, {.clear_color = {0, 0, 1, 1}}));
        require(alpha.draw_indexed(blend.bind(transparent, index_buffer), 3));
        require(alpha.end_pass());
        submit(std::move(alpha));
        check(close(center(), {.5f, 0, .5f, 1}), "alpha blending failed");

        for (bool front_cull : {false, true}) {
            RenderEncoder cull;
            require(cull.begin_pass(target));
            require(cull.draw_indexed((front_cull ? front : back).bind(red, index_buffer), 3));
            require(cull.end_pass());
            submit(std::move(cull));
            check(close(center(), front_cull ? float4{0, 0, 0, 1} : float4{1, 0, 0, 1}),
                  "front-face or culling orientation differs from Metal");
        }
        RenderEncoder instances;
        require(instances.begin_pass(target));
        require(instances.draw_indexed(ordinary.bind(red, index_buffer), 3, 0, 2));
        require(instances.end_pass());
        submit(std::move(instances));
        check(close(center(), {0, 0, 1, 1}), "indexed instancing or integer varying failed");

        RenderEncoder clipped;
        require(clipped.begin_pass(target));
        require(clipped.set_viewport({0, 0, 16, 16}));
        require(clipped.set_scissor({4, 4, 8, 8}));
        require(clipped.draw_indexed(ordinary.bind(red, index_buffer), 3));
        require(clipped.end_pass());
        submit(std::move(clipped));
        auto pixels = require(target.download());
        check(close(pixels[8 * 32 + 8], {1, 0, 0, 1}) && close(pixels[24 * 32 + 8], {0, 0, 0, 1}) &&
                  close(pixels[8 * 32 + 2], {0, 0, 0, 1}),
              "viewport/scissor origin failed");

        using Packed = std::array<std::byte, 17>;
        using PackedIn = StageIO<Attribute<"enabled", bool, 0>, Attribute<"position", float4, 1>>;
        auto packed_vertex = make_vertex_shader<PackedIn, StageIO<Position>>(
            [](VertexInput<PackedIn> in, VertexOutput<StageIO<Position>> out) {
                if_(in.get<0>(), [&] { out.position(in.get<1>()); });
            });
        auto packed_fragment = make_fragment_shader<EmptyIO, Colors>(
            [](FragmentInput<EmptyIO>, FragmentOutput<Colors> out) { out.color(float4{0, 1, 0, 1}); });
        VertexLayout packed_layout{17};
        packed_layout.attribute<bool>(0, 0).attribute<float4>(1, 1);
        auto packed_pipeline = require(device.compile<Packed>(packed_vertex, packed_fragment, packed_layout));
        const std::array<float4, 3> positions{{{-1, -1, 0, 1}, {3, -1, 0, 1}, {-1, 3, 0, 1}}};
        std::array<Packed, 3> packed_data{};
        for (unsigned i = 0; i < 3; ++i) {
            packed_data[i][0] = std::byte{1};
            std::memcpy(packed_data[i].data() + 1, &positions[i], 16);
        }
        auto packed_buffer = device.create_vertex_buffer<Packed>(packed_data);
        RenderEncoder packed;
        require(packed.begin_pass(target));
        require(packed.draw_indexed(packed_pipeline.bind(packed_buffer, index_buffer), 3));
        require(packed.end_pass());
        submit(std::move(packed));
        check(close(center(), {0, 1, 0, 1}), "unaligned packed vertex or bool attribute failed");
        std::cout << "Vulkan depth, blend, cull, instancing, viewport/scissor and matrix varyings passed\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
