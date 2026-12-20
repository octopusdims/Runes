// Kevin Beason's smallpt, ported to Runes. https://www.kevinbeason.com/smallpt/
#include "common/film.hpp"
#include <runes/dsl/sugar.hpp>
using namespace runes;
using namespace runes::examples;

int main(int argc, char **argv) {
    Kernel2D smallpt = [](BufferReadWrite<float3> image, UInt first, UInt count) {
        const auto id = dispatch_id(), size = dispatch_size();
        const auto pixel = id.y * size.x + id.x;
        Var state = (pixel + 1u) ^ (first * 0x9e3779b9u);
        auto random = [&] {
            const auto x = state * 747796405u + (2891336453u + 2u * pixel);
            state = x;
            const auto w = ((x >> ((x >> 28u) + 4u)) ^ x) * 277803737u;
            return (cast<float>(((w >> 22u) ^ w) >> 9u) + .5f) * 0x1p-23f;
        };
        auto tent = [&] {
            const auto u = 2.f * random() - 1.f;
            return select(u < 0.f, -1.f, 1.f) * (1.f - sqrt(1.f - abs(u)));
        };
        Var sum = float3{};
        $if (first > 0u) { sum = image.read(pixel); };
        $for (s, count) {
            const auto sx = cast<float>(id.x) + .5f * (cast<float>(s & 1u) + .5f + tent());
            const auto sy = cast<float>(id.y) + .5f * (cast<float>((s >> 1u) & 1u) + .5f + tent());
            const auto x = (sx - .5f * cast<float>(size.x)) / cast<float>(size.y);
            const auto y = .5f - sy / cast<float>(size.y);
            const Float3 camera = float3{50, 52, 295.6f}, forward = float3{0, -.0425734f, -.9990933f};
            Var d = normalize(forward + .5135f * (float3{1, 0, 0} * x + float3{0, .9990933f, -.0425734f} * y));
            Var o = camera + 140.f * d, weight = float3{1, 1, 1};
            Var depth = 0u;
            $loop {
                // Use planes to avoid cancellation with large FP32 spheres.
                const auto walls = max((float3{1, 0, 0} - o) / d, (float3{99, 81.6f, 170} - o) / d);
                Var t = min_component(walls);
                Var n = select(t == walls.x, float3{1, 0, 0},
                               select(t == walls.y, float3{0, 1, 0}, float3{0, 0, 1}));
                Var material = 0u;
                auto sphere = [&](Float3 center, unsigned kind) {
                    const auto v = center - o, r = v - d * dot(v, d);
                    const auto b = dot(v, d);
                    const auto det = 16.5f * 16.5f - dot(r, r);
                    const auto h = sqrt(max(det, 0.f));
                    const auto hit = select(b - h > .001f, b - h, b + h);
                    $if (all(det > 0.f, hit > .001f, hit < t)) {
                        t = hit;
                        n = normalize(d * hit - v);
                        material = kind;
                    };
                };
                sphere(float3{27, 16.5f, 47}, 1u);
                sphere(float3{73, 16.5f, 78}, 2u);
                o += t * d;
                const auto entering = dot(n, d) < 0.f;
                const auto normal = select(entering, n, -n);
                $if (material == 0u) {
                    const auto delta = o - float3{50, 81.6f, 81.6f};
                    $if (all(normal.y < 0.f, dot(delta, delta) < 320.f)) { sum += 12.f * weight; $break; };
                    $if (normal.z < 0.f) { $break; };
                    weight *= select(normal.x > 0.f, float3{.75f, .25f, .25f},
                                     select(normal.x < 0.f, float3{.25f, .25f, .75f}, float3{.75f, .75f, .75f}));
                    const auto z = 2.f * random() - 1.f, phi = 6.2831853f * random();
                    const auto r = sqrt(1.f - z * z);
                    d = normalize(normal + dsl::make_float3(r * cos(phi), r * sin(phi), z));
                } $else {
                    const auto cos_i = saturate(-dot(d, normal)), eta = select(entering, 1.f / 1.5f, 1.5f);
                    const auto k = 1.f - eta * eta * (1.f - cos_i * cos_i);
                    const auto cos_t = sqrt(max(k, 0.f));
                    const auto fresnel = .04f + .96f * pow(1.f - select(entering, cos_i, cos_t), 5.f);
                    $if (all(material == 2u, k > 0.f, random() >= fresnel)) {
                        d = normalize(d * eta + normal * (eta * cos_i - cos_t));
                    } $else { d = normalize(d + 2.f * cos_i * normal); };
                    weight *= .999f;
                };
                o += normal * select(dot(d, normal) > 0.f, .0002f, -.0002f);
                depth += 1u;
                $if (depth > 5u) {
                    const auto p = min(.95f, max_component(weight));
                    $if (random() >= p) { $break; };
                    weight /= p;
                };
            };
        };
        image.write(pixel, sum);
    };
    return run_example([&] {
        Film film{argc, argv, 1024, 768, 256};
        auto shader = film.compile(smallpt);
        auto image = film.device.create_buffer<float3>(film.width * film.height);
        for (unsigned first = 0; first < film.spp; first += 64) {
            CommandEncoder cmd;
            const auto count = std::min(64u, film.spp - first);
            require(cmd.dispatch(shader(image, first, count), DispatchSize::two(film.width, film.height)));
            require(require(film.device.submit(std::move(cmd))).wait());
        }
        film.save(image, [&](float x) { return x / film.spp; });
    });
}
