// Render the same height function as scalar values or as a lit relief.
// Usage: runes-autodiff-relief [--backend vulkan|metal|cpu|interpreter] [--view relief|slope] [--out relief.ppm]
#include "common/sequence.hpp"
#include <runes/autodiff.hpp>
#include <runes/math.hpp>

using namespace runes;
using namespace runes::examples;

int main(int argc, char **argv) {
    return run_example([&] {
        auto device = create_device_or_skip(parse_backend_arg(argc, argv, default_compute_backend()));
        const auto view = parse_value_arg(argc, argv, "--view").value_or("relief");
        check(view == "height" || view == "relief" || view == "normal", "unknown view");

        Callable<float(float2)> height = [](Float2 p) {
            const auto u = p.x + .34f * sin(2.5f * p.y + sin(3.f * p.x));
            const auto v = p.y + .21f * sin(3.f * u + 2.f * p.y);
            const auto r = sqrt(u * u + v * v + .015f);
            const auto phase = 9.f * r - 3.f * u + 1.5f * sin(4.f * v);
            return .095f * sin(phase) + .012f * sin(6.f * phase + u)
                 + .002f * sin(19.f * phase) + .15f * sin(4.f * v - u);
        };
        const auto gradient = require(ad::grad(height));

        Kernel2D shade = [=](BufferWrite<float4> image, Float3 light) {
            const auto id = dispatch_id(), size = dispatch_size();
            const auto p = dsl::make_float2(cast<float>(id.x) + .5f - .5f * cast<float>(size.x),
                                            cast<float>(id.y) + .5f - .5f * cast<float>(size.y))
                           * (2.4f / cast<float>(size.y));
            const auto g = gradient(p).get<0>();
            const auto n = normalize(dsl::make_float3(-g.x, -g.y, 1.f));
            const auto sun = normalize(light);
            const auto diffuse = saturate(dot(n, sun));
            const auto specular = pow(saturate(dot(n, normalize(sun + float3{0, 0, 1}))), 30.f);
            const auto h = saturate(.5f + 1.75f * height(p));
            const auto lit = lerp(float3{.065f, .093f, .145f}, float3{.96f, .59f, .31f}, h)
                         * (.32f + .87f * diffuse) + specular * float3{.67f, .54f, .38f};
            const auto color = view == "normal" ? n * .5f + .5f
                             : view == "height" ? dsl::make_float3(h, h, h) : lit;
            image.write(id.y * size.x + id.x, dsl::make_float4(color.x, color.y, color.z, 1.f));
        };
        auto pipeline = require(device.compile(shade));
        render_sequence(device, argc, argv, "relief.ppm", [&](auto &out, float time) {
            const float a = 6.2831853f * time - 2.24f;
            return pipeline(out, float3{std::cos(a), std::sin(a), .55f});
        });
    });
}
