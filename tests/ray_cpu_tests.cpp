#include <runes/cpu.hpp>
#include "ray_test_cases.hpp"
#include "../src/backends/cpu/raytracing.hpp"
#include <limits>
#include <random>

namespace {
void near_origin_interval() {
    using namespace runes;
    using namespace runes::tests::ray;
    auto device = require(cpu::create_device({.worker_threads = 1}));
    auto rt = require(raytracing::create_device(device));
    const std::array vertices{float3{-2.f, -2.f, 0.f}, float3{2.f, -2.f, 0.f}, float3{2.f, 2.f, 0.f},
                              float3{-2.f, 2.f, 0.f}};
    const std::array indices{0u, 1u, 2u, 0u, 2u, 3u};
    const auto mesh = require(rt.create_mesh(
        require(device.create_buffer<float3>(std::span{vertices}, BufferUsage::acceleration_build_input)),
        require(device.create_buffer<std::uint32_t>(std::span{indices}, BufferUsage::acceleration_build_input))));
    const std::array instances{raytracing::Instance{.mesh = mesh}};
    const auto accel = require(rt.create_accel(instances));
    void *native = cpu::internal::acceleration_binding(*accel.state());
    cpu::internal::Invocation invocation{};
    invocation.buffers = &native;
    for (const float offset :
         {0.f, std::numeric_limits<float>::denorm_min(), 16.f * std::numeric_limits<float>::denorm_min(), 1e-7f})
        for (const float x : {-1.f, 1.f})
            for (const float z : {-1.f, 1.f})
                for (const auto any_hit : {0u, 1u}) {
                    const std::array ray{.1f, .23f, offset, 0.f, x, .0211108f, z * .97486f, 1.f};
                    std::array<std::uint32_t, 6> scalar{}, vectorized{};
                    cpu::internal::trace_ray_reference(&invocation, 0, ray.data(), 255u, any_hit, scalar.data());
                    cpu::internal::trace_ray(&invocation, 0, ray.data(), 255u, any_hit, vectorized.data());
                    check(scalar == vectorized, "near-origin SIMD query disagrees with scalar traversal");
                    check(bool(vectorized[0]) == (offset == 0.f || z < 0.f),
                          "projected cancellation moved a plane hit across the ray origin");
                }
}

void singleton_accel() {
    using namespace runes;
    using namespace runes::tests::ray;
    auto device = require(cpu::create_device({.worker_threads = 1}));
    auto rt = require(raytracing::create_device(device));
    const std::array vertices{float3{-1, -1, 0}, float3{1, -1, 0}, float3{1, 1, 0}, float3{-1, 1, 0}};
    const std::array indices{0u, 1u, 2u, 0u, 2u, 3u};
    const auto mesh = require(rt.create_mesh(
        require(device.create_buffer<float3>(std::span{vertices}, BufferUsage::acceleration_build_input)),
        require(device.create_buffer<std::uint32_t>(std::span{indices}, BufferUsage::acceleration_build_input))));
    raytracing::Instance instance{.mesh = mesh, .mask = 2u};
    instance.object_to_world.columns[0][0] = 2.f;
    instance.object_to_world.columns[1][1] = 3.f;
    instance.object_to_world.columns[2][2] = 4.f;
    instance.object_to_world.columns[3] = float4{1, -2, 5, 1};
    const std::array one{instance};
    auto masked = instance;
    masked.mask = 0;
    const std::array two{instance, masked};
    const auto singleton = require(rt.create_accel(one)), general = require(rt.create_accel(two));
    void *single_native = cpu::internal::acceleration_binding(*singleton.state());
    void *general_native = cpu::internal::acceleration_binding(*general.state());
    cpu::internal::Invocation single_invocation{}, general_invocation{};
    single_invocation.buffers = &single_native;
    general_invocation.buffers = &general_native;
    const auto tiny = std::numeric_limits<float>::denorm_min();
    const std::array<std::array<float, 8>, 9> rays{{
        {1, -2, 9, 0, 0, 0, -2, 10},
        {1, -2, 9, 2, -tiny, tiny, -2, 2},
        {1, -2, 5, 0, -0.f, 0, -1, 1},
        {10, -2, 9, 0, tiny, 0, -2, 10},
        {1, -2, 9, 0, 0, 0, -2, 1},
        {1, -2, 1, 0, 0, 0, -2, 10},
        {1, -2, 9, 3, 0, 0, -2, 2},
        {1, -2, 9, 0, 0, 0, -2, INFINITY},
        {1, -2, 9, 0, INFINITY, 0, -2, 10},
    }};
    const std::array expected{true, true, true, false, false, false, false, true, false};
    for (unsigned i = 0; i < rays.size(); ++i)
        for (const auto mask : {0u, 1u, 2u, 3u, 255u, 256u, UINT32_MAX})
            for (const auto any_hit : {0u, 1u}) {
                std::array<std::uint32_t, 6> direct{}, traversed{}, scalar{};
                cpu::internal::trace_ray(&single_invocation, 0, rays[i].data(), mask, any_hit, direct.data());
                cpu::internal::trace_ray(&general_invocation, 0, rays[i].data(), mask, any_hit, traversed.data());
                cpu::internal::trace_ray_reference(&single_invocation, 0, rays[i].data(), mask, any_hit, scalar.data());
                check(direct == traversed && direct == scalar, "singleton and general affine traversal differ");
                check(bool(direct[0]) == (expected[i] && (mask & 2u)), "singleton interval or mask changed hit");
            }
}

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
    for (unsigned n = 0; n < 4099; ++n) {
        origins.push_back(float4{coordinate(random), coordinate(random), 3.f, .001f});
        directions.push_back(float4{slope(random), slope(random), -2.f, n % 7 == 0 ? 1.f : 10.f});
    }
    for (const auto point : {float3{0.f, 0.f, 3.f}, float3{16.f, 16.f, 3.f}, float3{8.f, 8.f, 3.f}}) {
        origins.push_back(float4{point[0], point[1], point[2], .001f});
        directions.push_back(float4{std::numeric_limits<float>::denorm_min(), 0.f, -2.f, 10.f});
    }
    const auto count = static_cast<unsigned>(origins.size());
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
    void *native = cpu::internal::acceleration_binding(*accel.state());
    cpu::internal::Invocation invocation{};
    invocation.buffers = &native;
    for (unsigned n = 0; n < count; ++n) {
        const std::array<float, 8> ray{origins[n][0],    origins[n][1],    origins[n][2],    origins[n][3],
                                       directions[n][0], directions[n][1], directions[n][2], directions[n][3]};
        std::array<std::uint32_t, 6> scalar{}, vectorized{};
        cpu::internal::trace_ray_reference(&invocation, 0, ray.data(), 255u, 0, scalar.data());
        cpu::internal::trace_ray(&invocation, 0, ray.data(), 255u, 0, vectorized.data());
        check(scalar == vectorized, "SIMD packet traversal disagrees with the scalar reference");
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
        near_origin_interval();
        singleton_accel();
        randomized_mesh();
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
