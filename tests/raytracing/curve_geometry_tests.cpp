#include "raytracing/curve_data.hpp"
#include <iostream>
#include <stdexcept>

using namespace runes;
using namespace runes::raytracing::detail;

namespace {
void check(bool condition, const char *message) {
    if (!condition)
        throw std::runtime_error{message};
}
float4 evaluate(const std::array<float4, 4> &p, double u) {
    const double v = 1. - u;
    const std::array weights{v * v * v, 3. * v * v * u, 3. * v * u * u, u * u * u};
    float4 result{};
    for (unsigned a = 0; a != 4; ++a)
        for (unsigned i = 0; i != 4; ++i)
            result[a] += float(weights[i] * p[i][a]);
    return result;
}
} // namespace

int main() {
    try {
        const std::array p{float4{-1, -2, .2f, .02f}, float4{.7f, -.3f, -.4f, .3f}, float4{-.2f, .4f, .1f, .06f},
                           float4{.9f, 1.7f, -.2f, .17f}};
        const auto span = prepare_curve_span(std::span<const float4, 4>{p});
        check(bool(span), "round span preparation failed");
        for (unsigned sample = 0; sample <= 4096; ++sample) {
            const double u = double(sample) / 4096., u2 = u * u, u3 = u2 * u;
            const std::array weights{(1. - 3. * u + 3. * u2 - u3) / 6., (4. - 6. * u2 + 3. * u3) / 6.,
                                     (1. + 3. * u + 3. * u2 - 3. * u3) / 6., u3 / 6.};
            const auto value = evaluate(span->center, u);
            for (unsigned a = 0; a != 4; ++a) {
                double source = 0.;
                for (unsigned i = 0; i != 4; ++i)
                    source += weights[i] * p[i][a];
                check(std::abs(value[a] - source) < 3e-7, "B-spline to Bezier basis mismatch");
                if (a < 3) {
                    check(double(value[a]) - value[3] >= span->lower[a], "round lower bound is not conservative");
                    check(double(value[a]) + value[3] <= span->upper[a], "round upper bound is not conservative");
                }
            }
        }
        const std::array straight{float4{0, -2, 0, .25f}, float4{0, -1, 0, .25f}, float4{0, 0, 0, .25f},
                                  float4{0, 1, 0, .25f}};
        const std::array normals{float3{0, 0, 1}, float3{0, 0, 1}, float3{0, 0, 1}, float3{0, 0, 1}};
        const auto ribbon = prepare_curve_span(std::span<const float4, 4>{straight}, normals);
        check(bool(ribbon), "ribbon span preparation failed");
        check(ribbon->lower[2] < -std::numeric_limits<float>::min() &&
                  ribbon->upper[2] > std::numeric_limits<float>::min(),
              "planar ribbon bounds flush to zero");
        for (const auto &w : ribbon->width)
            check(w[0] == -.25f && w[1] == 0.f && w[2] == 0.f, "ribbon orientation or half-width mismatch");
        auto parallel = normals;
        parallel.fill(float3{0, 1, 0});
        check(!prepare_curve_span(std::span<const float4, 4>{straight}, parallel),
              "degenerate ribbon orientation accepted");
        std::cout << "B-spline basis, varying-radius bounds and ribbon orientation passed\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
