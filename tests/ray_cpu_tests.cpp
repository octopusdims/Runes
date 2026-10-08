#include <runes/cpu.hpp>
#include "ray_test_cases.hpp"
#include <random>

namespace {
void randomized_mesh() {
    using namespace runes;
    using namespace runes::tests::ray;
    auto device = require(cpu::create_device({.worker_threads = 4}));
    auto rt = require(raytracing::create_device(device));
    std::vector<float3> vertices;
    std::vector<std::uint32_t> indices;
    for (unsigned y = 0; y < 16; ++y)
        for (unsigned x = 0; x < 16; ++x) {
            const auto base = static_cast<std::uint32_t>(vertices.size());
            vertices.insert(vertices.end(),
                            {float3{float(x), float(y), 0.f}, float3{float(x + 1), float(y), 0.f},
                             float3{float(x), float(y + 1), 0.f}, float3{float(x + 1), float(y + 1), 0.f}});
            indices.insert(indices.end(), {base, base + 1, base + 2, base + 1, base + 3, base + 2});
        }
    // A degenerate primitive must not create a hit or disturb neighboring leaves.
    indices.insert(indices.end(), {0u, 0u, 0u});
    const auto v = require(device.create_buffer<float3>(std::span{vertices}, BufferUsage::acceleration_build_input));
    const auto i =
        require(device.create_buffer<std::uint32_t>(std::span{indices}, BufferUsage::acceleration_build_input));
    const auto mesh = require(rt.create_mesh(v, i));
    const std::array instances{raytracing::Instance{.mesh = mesh}};
    const auto accel = require(rt.create_accel(instances));
    std::mt19937 random{0x52554e45u};
    std::uniform_real_distribution<float> coordinate(-1.f, 17.f), slope(-.3f, .3f);
    std::vector<float4> origins, directions;
    constexpr unsigned count = 4099;
    for (unsigned n = 0; n < count; ++n) {
        origins.push_back(float4{coordinate(random), coordinate(random), 3.f, .001f});
        directions.push_back(float4{slope(random), slope(random), -2.f, n % 7 == 0 ? 1.f : 10.f});
    }
    const auto o = require(device.create_buffer<float4>(std::span{origins}));
    const auto d = require(device.create_buffer<float4>(std::span{directions}));
    auto out = device.create_buffer<float4>(count);
    auto ids = device.create_buffer<uint3>(count);
    Kernel1D kernel = [](AccelRef scene, BufferRead<float4> origin, BufferRead<float4> direction,
                         BufferWrite<float4> out, BufferWrite<uint3> ids) {
        const auto n = dispatch_id().x;
        const auto ray = unpack(origin.read(n), direction.read(n));
        write_hit(scene.trace_closest(ray), scene.occluded(ray), n, out, ids);
    };
    const auto pipeline = require(device.compile(kernel));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(accel, o, d, out, ids), count, 64u));
    require(require(device.submit(std::move(commands))).wait());
    const auto actual = require(out.download());
    const auto actual_ids = require(ids.download());
    for (unsigned n = 0; n < count; ++n) {
        const double x = double(origins[n][0]) + 1.5 * directions[n][0];
        const double y = double(origins[n][1]) + 1.5 * directions[n][1];
        const bool hit = directions[n][3] >= 1.5f && x >= 0. && x <= 16. && y >= 0. && y <= 16.;
        check(actual_ids[n][0] == unsigned(hit), "random mesh hit disagrees with analytic plane");
        near(actual[n][0], hit ? 1.5f : directions[n][3], "random mesh distance");
        near(actual[n][3], float(hit), "random mesh any-hit");
        if (hit) {
            const auto primitive = actual_ids[n][2];
            check(primitive < 512, "degenerate triangle produced a hit");
            const auto a = vertices[indices[primitive * 3]], b = vertices[indices[primitive * 3 + 1]],
                       c = vertices[indices[primitive * 3 + 2]];
            const auto u = actual[n][1], w = actual[n][2];
            near(a[0] * (1.f - u - w) + b[0] * u + c[0] * w, static_cast<float>(x), "random mesh barycentric x");
            near(a[1] * (1.f - u - w) + b[1] * u + c[1] * w, static_cast<float>(y), "random mesh barycentric y");
        }
    }
    const std::array bad_indices{0u, 1u, UINT32_MAX};
    check(!rt.create_mesh(v, require(device.create_buffer<std::uint32_t>(std::span{bad_indices},
                                                                         BufferUsage::acceleration_build_input))),
          "out-of-range triangle index accepted");
}
} // namespace

int main() {
    const auto result =
        runes::tests::ray::run("LLVM CPU", [] { return runes::cpu::create_device({.worker_threads = 4}); });
    if (result) return result;
    try {
        randomized_mesh();
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
