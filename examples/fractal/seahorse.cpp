// Two scales of the Mandelbrot set. Each pixel averages a 4 by 4 grid of escape times.
#include "common/sequence.hpp"
#include <runes/math.hpp>

using namespace runes;
using namespace runes::examples;

int main(int argc, char **argv) {
    return run_example([&] {
        auto device = create_device_or_skip(parse_backend_arg(argc, argv, default_compute_backend()));
        const auto view = parse_value_arg(argc, argv, "--view").value_or("valley");
        check(view == "set" || view == "valley" || view == "spiral", "unknown view");
        const auto camera = view == "set" ? float3{-.625f, 0.f, 2.31f}
                          : view == "valley" ? float3{-.745f, .113f, .042f}
                                             : float3{-.7436439f, .1318259f, .0039f};
        Kernel2D mandelbrot = [](BufferWrite<float4> image, Float3 camera) {
            const auto id = dispatch_id(), size = dispatch_size();
            Var sum = float3{};
            for_(16u, [&](UInt s) {
                const auto u = cast<float>(id.x) + (cast<float>(s % 4u) + .5f) / 4.f;
                const auto v = cast<float>(id.y) + (cast<float>(s / 4u) + .5f) / 4.f;
                const auto step = camera.z / cast<float>(size.y);
                const auto cx = camera.x + (u - .5f * cast<float>(size.x)) * step;
                const auto cy = camera.y - (v - .5f * cast<float>(size.y)) * step;
                Var x = 0.f, y = 0.f;
                Var count = 0u;
                while_([&] { return all(count < 512u, x * x + y * y < 256.f); }, [&] {
                    const auto next = x * x - y * y + cx;
                    y = 2.f * x * y + cy;
                    x = next;
                    count += 1u;
                });
                if_(count < 512u, [&] {
                    const auto t = cast<float>(count) + 1.f - log2(.5f * log2(x * x + y * y));
                    const auto a = .5f - .5f * cos(3.25f * log2(1.f + t) + .058f * t);
                    const auto b = .5f + .5f * sin(.32f * t + .1f);
                    const auto sea = lerp(float3{.008f, .029f, .078f}, float3{.10f, .53f, .61f}, a * a);
                    const auto fire = lerp(float3{.99f, .39f, .14f}, float3{1.f, .95f, .72f}, b);
                    sum += lerp(sea, fire, pow(a, 6.f)) * saturate(t * .16f);
                });
            });
            const auto rgb = sum / 16.f + float3{.009f, .014f, .028f};
            image.write(id.y * size.x + id.x, dsl::make_float4(rgb.x, rgb.y, rgb.z, 1.f));
        };
        auto pipeline = require(device.compile(mandelbrot));
        render_sequence(device, argc, argv, "seahorse.ppm", [&](auto &out, float time) {
            // Zoom around a fixed point in the image. The two ends of the loop meet at rest.
            const float zoom = .5f + .5f * std::cos(6.2831853f * time);
            const float span = camera.z() * std::pow(2.31f / camera.z(), 1.f - zoom);
            const float t = (span - camera.z()) / 2.31f;
            return pipeline(out, float3{std::lerp(camera.x(), -.625f, t),
                                        std::lerp(camera.y(), 0.f, t), span});
        });
    });
}
