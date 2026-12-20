// A slab of emitting gas, with residual ratio tracking for RGB extinction.
#include "common/film.hpp"
#include <runes/dsl/sugar.hpp>
#include <numbers>
using namespace runes;
using namespace runes::examples;

template<class Extinction, class Sampler>
Float3 residual_ratio_tracking(Float distance, Float3 lo, Float3 hi,
                              Extinction&& sigma, Sampler&& uniform) {
    // Require 0 <= lo <= sigma(t) <= hi per channel, distance >= 0, and uniform() in (0, 1).
    const auto control = lo + .5f * (hi - lo);
    const auto bound = max_component(max(hi - control, control - lo));
    Var tr = float3{1, 1, 1};
    Var t = 0.f;
    $if (any(hi > lo)) {
        const auto rate = max(next_float_up(bound), 0x1p-126f);
        $while (t < distance) {
            const auto tau = -log2(uniform()) * std::numbers::ln2_v<float>;
            const auto next = max(next_float_up(t), t + tau / rate);
            $if (next >= distance) { $break; };
            tr *= exp(-control * (next - t));
            // Negative residuals produce valid weights above one.
            tr *= 1.f - (sigma(next) - control) / rate;
            t = next;
        };
    };
    return tr * exp(-control * (distance - t));
}

auto make_nebula() {
    return Kernel2D{[](BufferWrite<float3> image, UInt height, UInt row, UInt spp) {
        const auto id = dispatch_id(), size = dispatch_size();
        const auto y_pixel = id.y + row;
        const auto pixel = y_pixel * size.x + id.x;
        Var state = pixel + 1u;
        // PCG with a distinct odd increment per pixel and 23-bit samples in (0, 1).
        auto uniform = [&] {
            const auto x = state * 747796405u + (2891336453u + 2u * pixel);
            state = x;
            const auto w = ((x >> ((x >> 28u) + 4u)) ^ x) * 277803737u;
            return (cast<float>(((w >> 22u) ^ w) >> 9u) + .5f) * 0x1p-23f;
        };
        const auto h = cast<float>(height);
        const auto x = (2.f * cast<float>(id.x) + 1.f - cast<float>(size.x)) / h;
        const auto y = 1.f - (2.f * cast<float>(y_pixel) + 1.f) / h;
        // Orthographic rays through a unit slab of emitting gas and dust.
        auto field = [&](Float t) {
            Var q = dsl::make_float3(3.2f * x, 4.f * y, .58f * t + .3f * x);
            Var noise = 0.f, ridges = 0.f;
            // C++ unrolls the octaves during recording. $for and $while run on the device.
            for (float a : {.65f, .38f, .26f, .18f, .12f, .08f, .05f, .03f, .02f}) {
                q += .48f * sin(q.yzx());
                const auto n = sin(q.x + sin(q.z)) * cos(q.y + sin(q.x));
                noise += a * n;
                ridges += a * exp(-24.f * n * n);
                q = 2.07f * (q.yzx() - .666667f * (q.x + q.y + q.z)) + float3{2, 5, 3};
            }
            const auto edge = y + .3f * x + .7f * noise + .19f * ridges;
            return dsl::make_float2(edge, exp(1.65f * ridges - 1.18f + .84f * noise));
        };
        const Float3 upper = float3{3.f, 4.f, 5.f};
        auto sigma = [&](Float t) { return upper * saturate(.4f - 2.f * field(t).x); };
        const Float3 amber = float3{2.8f, 1.15f, .38f}, blue = float3{.16f, .54f, 1.1f};
        const auto r2 = (x - .17f) * (x - .17f) + (y - .24f) * (y - .24f);
        const auto glow = exp(-2.45f * r2);
        const auto foreground_star = pow(uniform(), 600.f) * (1.f + 16.f * exp(-14.f * r2));
        Var radiance = float3{};
        $for (i, spp) {
            // Estimate the integral of T(0,t) * source(t) with one sample per stratum.
            const auto t = (cast<float>(i) + uniform()) / cast<float>(spp);
            const auto f = field(t);
            const auto rim = exp(-16.f * abs(f.x));
            const auto gas = blue * (.019f + .72f * glow) * saturate(.6f + f.x);
            const auto source = f.y * (amber * rim + gas) + .34f * exp(-22.f * r2);
            const auto tr = residual_ratio_tracking(t, float3{}, upper, sigma, uniform);
            radiance += tr * source;
        };
        image.write(pixel, radiance / cast<float>(spp) + foreground_star + float3{.001f, .002f, .006f});
    }};
}

int main(int argc, char **argv) {
    return run_example([&] {
        Film film{argc, argv, 1280, 720, 2048};
        auto shader = film.compile(make_nebula());
        auto image = film.device.create_buffer<float3>(film.width * film.height);
        // Bound the work in each submission without changing the random stream.
        for (unsigned row = 0; row < film.height; row += film.rows) {
            CommandEncoder cmd;
            require(cmd.dispatch(shader(image, film.height, row, film.spp), film.strip(row)));
            require(require(film.device.submit(std::move(cmd))).wait());
        }
        film.save(image, [](float x) { return x / (1.f + x); });
    });
}
