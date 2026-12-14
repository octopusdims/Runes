// 10_callable_autodiff.cpp
// Differentiating a pure Runes `Callable` with forward-mode `ad::jvp` and
// reverse-mode `ad::grad`, running batched evaluation via `Runes::Algorithms`,
// and checking both results against central finite differences.
//
// Usage: runes-callable-autodiff [--backend interpreter|cpu|vulkan|metal]

#include "common/example_helpers.hpp"
#include <runes/algorithms.hpp>
#include <runes/autodiff.hpp>
#include <runes/math.hpp>

#include <array>
#include <cmath>
#include <iostream>
#include <span>

using namespace runes;
using namespace runes::examples;

namespace {
float eval_energy_host(float3 v) {
    const float len = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    const float t = std::clamp(0.5f + 0.5f * (v[0] / len), 0.f, 1.f);
    const float cosine = -0.99f + (0.99f - (-0.99f)) * t;
    return std::pow(len, 2.5f) + std::acos(cosine);
}

float3 finite_diff_grad(float3 v) {
    constexpr float eps = 1e-3f;
    float3 g{};
    for (unsigned axis = 0; axis < 3; ++axis) {
        auto plus = v;
        auto minus = v;
        plus[axis] += eps;
        minus[axis] -= eps;
        g[axis] = (eval_energy_host(plus) - eval_energy_host(minus)) / (2.f * eps);
    }
    return g;
}
} // namespace

int main(int argc, char **argv) {
    return run_example([&] {
        const auto backend = parse_backend_arg(argc, argv, default_compute_backend());
        auto device = create_device_or_skip(backend);

        Callable<float(float3)> energy = [](Float3 v) {
            // Keep `acos` away from its +/-1 derivative singularities.
            const auto cosine = lerp(-0.99f, 0.99f, saturate(0.5f + 0.5f * normalize(v).x));
            return pow(length(v), 2.5f) + acos(cosine);
        };

        // Transform the pure Callable once on the host before kernel recording.
        const auto gradient = require(ad::grad(energy));
        const auto forward = require(ad::jvp(energy));

        const std::array<float3, 2> points{float3{1.f, 2.f, 3.f}, float3{2.f, -1.f, 1.f}};
        const std::array<float3, 2> tangents{float3{0.5f, -0.25f, 1.f}, float3{-1.f, 0.5f, 0.25f}};

        auto in_points = require(device.create_buffer<float3>(std::span{points}));
        auto in_tangents = require(device.create_buffer<float3>(std::span{tangents}));
        auto out_grads = device.create_buffer<float3>(points.size());
        auto out_jvp = device.create_buffer<float>(points.size());

        auto mapped = require(algorithms::prepare_map(
            device,
            std::tuple{algorithms::read_view(in_points), algorithms::read_view(in_tangents)},
            std::tuple{algorithms::write_view(out_grads), algorithms::write_view(out_jvp)},
            [gradient, forward](Float3 point, Float3 tangent) {
                return std::tuple{gradient(point).get<0>(), forward(point, tangent).get<1>()};
            }));

        CommandEncoder commands;
        require(mapped.encode(commands));
        auto grad_rb = require(commands.download(out_grads));
        auto jvp_rb = require(commands.download(out_jvp));
        require(require(device.submit(std::move(commands))).wait());

        const auto grads = require(grad_rb.wait());
        const auto jvps = require(jvp_rb.wait());

        for (std::size_t i = 0; i < points.size(); ++i) {
            const auto ref = finite_diff_grad(points[i]);
            for (unsigned c = 0; c < 3; ++c) {
                check_near(grads[i][c], ref[c], 2e-2f, "ad::grad vs finite diff");
            }
            const float dot_ref = grads[i][0] * tangents[i][0] +
                                  grads[i][1] * tangents[i][1] +
                                  grads[i][2] * tangents[i][2];
            check_near(jvps[i], dot_ref, 1e-3f, "ad::jvp vs dot(grad, tangent)");
            std::cout << "point[" << i << "] grad=(" << grads[i][0] << ", " << grads[i][1]
                      << ", " << grads[i][2] << ") jvp=" << jvps[i] << '\n';
        }
    });
}
