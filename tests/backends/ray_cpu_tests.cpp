#include "../common/cpu_test_device.hpp"
#include <runes/backends/cpu.hpp>
#include "../common/ray_test_cases.hpp"
#include "backends/cpu/raytracing.hpp"
#include "backends/cpu/embree.hpp"
#include <bit>
#include <limits>
#include <random>

namespace {
unsigned vector_width = 0;
void split_packets() {
    using namespace runes;
    using namespace runes::tests::ray;
    using namespace runes::cpu::detail;
    for (unsigned bits = 0; bits < 8; ++bits) {
        const RayPacketCapabilities caps{bool(bits & 1), bool(bits & 2), bool(bits & 4)};
        for (unsigned width : {1u, 4u, 8u, 16u}) {
            unsigned expected = 1;
            for (unsigned i = 0; i < 3; ++i)
                if ((bits & (1u << i)) && (4u << i) <= width) expected = 4u << i;
            check(caps.select(width) == expected, "native ray packet width selection");
        }
    }
    auto device = std::make_shared<EmbreeDevice>();
    const std::array vertices{float3{-2, -2, 0}, float3{2, -2, 0},
                              float3{2, 2, 0}, float3{-2, 2, 0}};
    // Shared diagonal and a degenerate triangle exercise traversal boundaries.
    const std::array indices{0u, 1u, 2u, 0u, 2u, 3u, 0u, 0u, 0u};
    EmbreeScene mesh{device};
    mesh.build_mesh(std::as_bytes(std::span{vertices}), std::as_bytes(std::span{indices}));
    for (const auto caps : {RayPacketCapabilities{}, RayPacketCapabilities{true, true, false},
                           RayPacketCapabilities{true, false, false}, RayPacketCapabilities{false, false, false}}) {
        EmbreeScene accel{device, caps};
        float4x4 transform{};
        for (unsigned i = 0; i < 4; ++i) transform(i, i) = 1.f;
        accel.add_instance(0, mesh, transform, 1u);
        transform.columns[3] = float4{0, 0, 2, 1};
        accel.add_instance(1, mesh, transform, 2u);
        accel.commit();
        for (unsigned width : {4u, 8u, 16u})
            for (unsigned active : {0u, 1u, 0x80u, 0x180u, 0x8108u, 0xaaaau, 0xffffu})
                for (bool any_hit : {false, true}) {
                    active &= (1u << width) - 1u;
                    std::array<float, 128> rays;
                    rays.fill(std::numeric_limits<float>::quiet_NaN());
                    std::array<std::uint32_t, 16> masks{};
                    std::array<std::uint32_t, 97> result;
                    result.fill(0xdeadbeefu);
                    std::array<std::array<std::uint32_t, 6>, 16> reference{};
                    for (unsigned lane = 0; lane < width; ++lane) {
                        masks[lane] = std::array{1u, 2u, 0u, 255u}[lane % 4];
                        if (!(active & (1u << lane))) continue;
                        const auto z = lane % 5 == 0 ? 2.00001f : 4.f;
                        const auto dz = lane % 5 == 0 ? -0.00001f : -1.f;
                        const auto dx = lane % 5 == 0 ? 1.f : 0.f;
                        const std::array ray{lane % 7 == 0 ? 8.f : .25f, lane % 3 == 0 ? .25f : -.25f,
                                             z, 0.f, dx, 0.f, dz, 1e7f};
                        for (unsigned c = 0; c < 8; ++c) rays[c * width + lane] = ray[c];
                        accel.trace(ray.data(), masks[lane], any_hit, reference[lane].data());
                    }
                    accel.trace_simd(rays.data(), masks.data(), active, any_hit, width, result.data());
                    for (unsigned lane = 0; lane < width; ++lane)
                        for (unsigned c = 0; c < 6; ++c) {
                            const auto actual = result[c * width + lane], expected = reference[lane][c];
                            if (c == 1 || c >= 4) {
                                const auto a = std::bit_cast<float>(actual), b = std::bit_cast<float>(expected);
                                near(a, b, "split ray value");
                                check(std::abs(a - b) <= 1e-6f + 1e-5f * std::abs(b),
                                      "split ray value exceeds fixed error bound");
                            } else
                                check(actual == expected, "split ray identity or inactive lane");
                        }
                    check(result[6 * width] == 0xdeadbeefu, "split ray result overrun");
                }
    }
}

void packet_queries() {
    using namespace runes;
    using namespace runes::tests::ray;
    auto device = require(runes::tests::create_cpu_device({.worker_threads = 1}, vector_width));
    auto rt = require(raytracing::create_device(device));
    const std::array vertices{float3{-2, -2, 0}, float3{2, -2, 0}, float3{0, 2, 0}};
    const std::array indices{0u, 1u, 2u};
    const auto mesh = require(rt.create_mesh(
        require(device.create_buffer<float3>(std::span{vertices}, BufferUsage::acceleration_build_input)),
        require(device.create_buffer<std::uint32_t>(std::span{indices}, BufferUsage::acceleration_build_input))));
    raytracing::Instance first{.mesh = mesh, .mask = 1u}, second{.mesh = mesh, .mask = 2u};
    second.object_to_world.columns[3] = float4{0, 0, 2, 1};
    const std::array instances{first, second};
    const auto accel = require(rt.create_accel(instances));
    void *native = cpu::detail::acceleration_binding(*accel.state());
    cpu::detail::Invocation invocation{};
    invocation.buffers = &native;
    // Sparse SIMD packets retain their original lane positions, including
    // inactive NaN rays. Exercise every mask rather than only active prefixes.
    for (unsigned width : {4u, 8u, 16u})
    for (unsigned active = 0; active < (1u << width); ++active)
        for (unsigned any_hit = 0; any_hit < 2; ++any_hit) {
            std::array<float, 128> rays;
            rays.fill(std::numeric_limits<float>::quiet_NaN());
            std::array<std::uint32_t, 16> masks;
            for (unsigned lane = 0; lane < 16; ++lane)
                masks[lane] = std::array{257u, 258u, 0u, 255u}[lane % 4];
            std::array<std::uint32_t, 97> results;
            results.fill(0xdeadbeefu);
            std::array<std::array<std::uint32_t, 6>, 16> expected{};
            for (unsigned lane = 0; lane < width; ++lane) {
                if (!(active & (1u << lane))) continue;
                const std::array ray{lane == 3 ? 10.f : .1f, .2f, 4.f, .001f, 0.f, 0.f, -1.f, 10.f};
                for (unsigned c = 0; c < 8; ++c) rays[c * width + lane] = ray[c];
                cpu::detail::trace_ray(&invocation, 0, ray.data(), masks[lane], any_hit, expected[lane].data());
            }
            cpu::detail::trace_simd(&invocation, 0, rays.data(), masks.data(), active, any_hit, width, results.data());
            for (unsigned lane = 0; lane < width; ++lane)
                for (unsigned c = 0; c < 6; ++c) {
                    const auto actual = results[c * width + lane], reference = expected[lane][c];
                    if (c == 1 || c >= 4)
                        near(std::bit_cast<float>(actual), std::bit_cast<float>(reference), "sparse SIMD ray value");
                    else
                        check(actual == reference, "sparse SIMD ray identity or inactive lane");
                }
            check(results[6 * width] == 0xdeadbeefu, "SIMD query wrote beyond its result");
        }
}

void divergent_packets() {
    using namespace runes;
    using namespace runes::tests::ray;
    auto device = require(runes::tests::create_cpu_device({.worker_threads = 2}, vector_width));
    auto rt = require(raytracing::create_device(device));
    const std::array vertices{float3{-2, -2, 0}, float3{2, -2, 0}, float3{0, 2, 0}};
    const std::array indices{0u, 1u, 2u};
    const auto mesh = require(rt.create_mesh(
        require(device.create_buffer<float3>(std::span{vertices}, BufferUsage::acceleration_build_input)),
        require(device.create_buffer<std::uint32_t>(std::span{indices}, BufferUsage::acceleration_build_input))));
    raytracing::Instance instance{.mesh = mesh};
    const auto low = require(rt.create_accel(std::span{&instance, 1}));
    instance.object_to_world.columns[3] = float4{0, 0, 2, 1};
    const auto high = require(rt.create_accel(std::span{&instance, 1}));
    Kernel1D kernel = [](AccelRef low, AccelRef high, BufferWrite<float> output) {
        set_block_size(8);
        const auto lane = dispatch_id().x;
        Var<float> sum = 0.f;
        for_(0u, lane % 5u + 1u, 1u, [&](UInt i) {
            const Ray ray{float3{.1f, .2f, 3.f}, float3{0, 0, -1}, 0.f, 10.f};
            if_else((lane & 1u) == 0u,
                    [&] { sum.store(sum.load() + low.trace_closest(ray).t); },
                    [&] { sum.store(sum.load() + high.trace_closest(ray).t); });
            // Different lanes issue different query kinds and terminate at
            // different depths, leaving partial packets and multiple bindings.
            if_((i & 1u) == 0u, [&] { sum.store(sum.load() + cast<float>(high.occluded(ray))); });
        });
        output.write(lane, sum.load());
    };
    const auto pipeline = require(device.compile(kernel));
    auto output = device.create_buffer<float>(1029);
    if (vector_width > 1) {
        const auto &source = pipeline.generated_source();
        check(source.find("runes_cpu_trace_simd") != std::string::npos &&
              source.find("<" + std::to_string(vector_width) + " x float>") != std::string::npos,
              "SIMD kernel must use matching vector and ray packet widths");
    }
    CommandEncoder commands;
    require(commands.dispatch(pipeline(low, high, output), 1029u));
    require(require(device.submit(std::move(commands))).wait());
    const auto values = require(output.download());
    for (unsigned lane = 0; lane < values.size(); ++lane) {
        const auto iterations = lane % 5u + 1u;
        near(values[lane], float(iterations * (lane % 2u ? 1u : 3u) + (iterations + 1u) / 2u),
             "divergent packet used the wrong lane or acceleration");
    }
}

void private_ray_state() {
    using namespace runes;
    using namespace runes::tests::ray;
    auto device = require(runes::tests::create_cpu_device({.worker_threads = 2}, vector_width));
    const auto accel = scene(device);
    auto captured = device.create_buffer<float>(1);
    require(captured.upload(std::array{7.f}));
    Kernel3D kernel = [captured](AccelRef accel, BufferWrite<float> output) {
        set_block_size(4, 2, 2);
        Array<float, 7> scratch;
        const auto d = dispatch_id(), extent = dispatch_size();
        const auto lane = (d.z * extent.y + d.y) * extent.x + d.x;
        const auto index = lane % 7u;
        const auto initial = scratch.read(index);
        scratch.write(index, cast<float>(lane) + captured->read(0u));
        const auto hit = accel.trace_closest(Ray{float3{.25f, .25f, 3.f}, float3{0, 0, -2}, 0.f, 10.f});
        const auto shadow = accel.occluded(Ray{float3{4.f, .25f, 3.f}, float3{0, 0, -2}, 0.f, 10.f});
        output.write(lane, initial + scratch.read(index) + hit.t + cast<float>(shadow));
    };
    const auto pipeline = require(device.compile(kernel));
    auto output = device.create_buffer<float>(31 * 7 * 3);
    check(pipeline.generated_source().find("runes_cpu_trace_simd") == std::string::npos &&
          pipeline.generated_source().find("runes_cpu_trace_ray") != std::string::npos,
          "private-array kernels must retain scalar lowering");
    // Exercise specialized and generic entries in the same program, including
    // their independent scalar fallbacks and incomplete 3-D groups.
    for (const float value : {7.f, 11.f, 7.f}) {
        require(captured.upload(std::array{value}));
        CommandEncoder commands;
        require(commands.dispatch(pipeline(accel, output), DispatchSize{31, 7, 3}));
        require(require(device.submit(std::move(commands))).wait());
        const auto actual = require(output.download());
        for (unsigned lane = 0; lane < actual.size(); ++lane)
            near(actual[lane], float(lane) + value + 1.f,
                 "ray queries corrupted private state, 3-D IDs, captures or a saved hit");
    }
    Kernel1D cooperative = [](AccelRef accel, BufferWrite<float> out) {
        set_block_size(4);
        ThreadgroupArray<float, 4> shared;
        shared.write(thread_id().x, cast<float>(dispatch_id().x));
        threadgroup_barrier();
        const auto hit = accel.trace_closest(Ray{float3{.25f, .25f, 3.f}, float3{0, 0, -2}, 0.f, 10.f});
        threadgroup_barrier();
        out.write(dispatch_id().x, shared.read(thread_id().x) + hit.t);
    };
    const auto cooperative_pipeline = require(device.compile(cooperative));
    CommandEncoder commands;
    require(commands.dispatch(cooperative_pipeline(accel, output), 32u));
    require(require(device.submit(std::move(commands))).wait());
    const auto actual = require(output.download());
    for (unsigned lane = 0; lane < 32; ++lane)
        near(actual[lane], float(lane) + 1.f, "ray queries changed cooperative barrier semantics");
}

void offset_plane_queries() {
    using namespace runes;
    using namespace runes::tests::ray;
    auto device = require(runes::tests::create_cpu_device({.worker_threads = 1}, vector_width));
    auto rt = require(raytracing::create_device(device));
    const std::array vertices{float3{-2.f, -2.f, 0.f}, float3{2.f, -2.f, 0.f}, float3{2.f, 2.f, 0.f},
                              float3{-2.f, 2.f, 0.f}};
    const std::array indices{0u, 1u, 2u, 0u, 2u, 3u};
    const auto mesh = require(rt.create_mesh(
        require(device.create_buffer<float3>(std::span{vertices}, BufferUsage::acceleration_build_input)),
        require(device.create_buffer<std::uint32_t>(std::span{indices}, BufferUsage::acceleration_build_input))));
    const std::array instances{raytracing::Instance{.mesh = mesh}};
    const auto accel = require(rt.create_accel(instances));
    void *native = cpu::detail::acceleration_binding(*accel.state());
    cpu::detail::Invocation invocation{};
    invocation.buffers = &native;
    // Keep intersections separated from tnear/tfar. Native Embree does not
    // promise an exact hit/miss at a numerically ambiguous interval endpoint.
    for (const float offset : {1e-4f, 1e-2f})
        for (const float x : {-1.f, 1.f})
            for (const float z : {-1.f, 1.f})
                for (const auto any_hit : {0u, 1u}) {
                    const std::array ray{.1f, .23f, offset, 0.f, x, .0211108f, z * .97486f, 1.f};
                    std::array<std::uint32_t, 6> result{};
                    cpu::detail::trace_ray(&invocation, 0, ray.data(), 255u, any_hit, result.data());
                    check(bool(result[0]) == (z < 0.f), "offset plane ray has incorrect visibility");
                    if (!any_hit && result[0])
                        near(std::bit_cast<float>(result[1]), offset / .97486f, "offset plane distance");
                }
}

void singleton_accel() {
    using namespace runes;
    using namespace runes::tests::ray;
    auto device = require(runes::tests::create_cpu_device({.worker_threads = 1}, vector_width));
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
    void *single_native = cpu::detail::acceleration_binding(*singleton.state());
    void *general_native = cpu::detail::acceleration_binding(*general.state());
    cpu::detail::Invocation single_invocation{}, general_invocation{};
    single_invocation.buffers = &single_native;
    general_invocation.buffers = &general_native;
    const auto tiny = std::numeric_limits<float>::denorm_min();
    const std::array<std::array<float, 8>, 7> rays{{
        {1, -2, 9, 0, 0, 0, -2, 10},
        {1, -2, 9, .01f, -tiny, tiny, -2, 10},
        {1, -2, 5.5f, 0, -0.f, 0, -1, 1},
        {10, -2, 9, 0, tiny, 0, -2, 10},
        {1, -2, 9, 0, 0, 0, -2, 1},
        {1, -2, 1, 0, 0, 0, -2, 10},
        {1, -2, 9, 0, 0, 0, -2, INFINITY},
    }};
    const std::array expected{true, true, true, false, false, false, true};
    for (unsigned i = 0; i < rays.size(); ++i)
        for (const auto mask : {0u, 1u, 2u, 3u, 255u, 256u, UINT32_MAX})
            for (const auto any_hit : {0u, 1u}) {
                std::array<std::uint32_t, 6> direct{}, traversed{};
                cpu::detail::trace_ray(&single_invocation, 0, rays[i].data(), mask, any_hit, direct.data());
                cpu::detail::trace_ray(&general_invocation, 0, rays[i].data(), mask, any_hit, traversed.data());
                check(direct[0] == traversed[0], "singleton and general Embree scenes disagree on visibility");
                if (direct[0] && !any_hit) {
                    near(std::bit_cast<float>(direct[1]), std::bit_cast<float>(traversed[1]), "singleton hit distance");
                    check(direct[2] == traversed[2] && direct[3] < 2u && traversed[3] < 2u,
                          "singleton or general scene returned invalid hit IDs");
                }
                check(bool(direct[0]) == (expected[i] && (mask & 2u)), "singleton interval or mask changed hit");
            }
}

void randomized_mesh() {
    using namespace runes;
    using namespace runes::tests::ray;
    auto device = require(runes::tests::create_cpu_device({.worker_threads = 4}, vector_width));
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
    for (const auto point : {float3{.25f, .25f, 3.f}, float3{15.75f, 15.75f, 3.f}, float3{8.f, 8.f, 3.f}}) {
        origins.push_back(float4{point[0], point[1], point[2], .001f});
        directions.push_back(float4{0.f, 0.f, -2.f, 10.f});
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
    require(commands.dispatch(pipeline(accel, o, d, out, ids), count));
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

void build_input_snapshot() {
    using namespace runes;
    using namespace runes::tests::ray;
    auto device = require(runes::tests::create_cpu_device({.worker_threads = 1}, vector_width));
    auto first = require(raytracing::create_device(device));
    auto second = require(raytracing::create_device(device));
    std::array vertices{float3{0, 0, 0}, float3{1, 0, 0}, float3{0, 1, 0}};
    std::array indices{0u, 1u, 2u};
    auto v = require(device.create_buffer<float3>(std::span{vertices}, BufferUsage::acceleration_build_input));
    auto i = require(device.create_buffer<std::uint32_t>(std::span{indices}, BufferUsage::acceleration_build_input));
    const auto original = require(first.create_mesh(v, i));
    for (auto &vertex : vertices) vertex[2] = 2.f;
    require(v.upload(std::span<const float3>{vertices}));
    const auto shifted = require(second.create_mesh(v, i));
    for (auto &vertex : vertices) vertex = float3{100, 100, 100};
    indices.fill(0u);
    require(v.upload(std::span<const float3>{vertices}));
    require(i.upload(std::span<const std::uint32_t>{indices}));
    first = {};
    second = {};
    const std::array instances{raytracing::Instance{.mesh = original, .mask = 1u},
                               raytracing::Instance{.mesh = shifted, .mask = 2u}};
    const auto accel = require(require(raytracing::create_device(device)).create_accel(instances));
    void *native = cpu::detail::acceleration_binding(*accel.state());
    cpu::detail::Invocation invocation{};
    invocation.buffers = &native;
    const std::array ray{.25f, .25f, 3.f, 0.f, 0.f, 0.f, -1.f, 10.f};
    for (const auto mask : {1u, 2u, 255u}) {
        std::array<std::uint32_t, 6> hit{}, blocked{};
        cpu::detail::trace_ray(&invocation, 0, ray.data(), mask, 0u, hit.data());
        cpu::detail::trace_ray(&invocation, 0, ray.data(), mask, 1u, blocked.data());
        check(hit[0] == 1u && blocked[0] == 1u, "overwriting build inputs changed visibility");
        check(hit[2] == (mask == 1u ? 0u : 1u) && hit[3] == 0u, "cross-extension instance IDs changed");
        near(std::bit_cast<float>(hit[1]), mask == 1u ? 3.f : 1.f, "mesh did not retain its build snapshot");
    }
}

void closest_retry_progress() {
    using namespace runes;
    using namespace runes::tests::ray;
    const auto device = require(runes::tests::create_cpu_device({.worker_threads = 1}, vector_width));
    const auto rt = require(raytracing::create_device(device));
    const std::array vertices{float3{-100, -100, 0}, float3{100, -100, 0}, float3{100, 100, 0}, float3{-100, 100, 0}};
    const std::array indices{0u, 1u, 2u, 0u, 2u, 3u};
    const auto mesh = require(rt.create_mesh(
        require(device.create_buffer<float3>(std::span{vertices}, BufferUsage::acceleration_build_input)),
        require(device.create_buffer<std::uint32_t>(std::span{indices}, BufferUsage::acceleration_build_input))));
    const std::array instances{raytracing::Instance{.mesh = mesh}};
    const auto accel = require(rt.create_accel(instances));
    void *native = cpu::detail::acceleration_binding(*accel.state());
    cpu::detail::Invocation invocation{};
    invocation.buffers = &native;
    for (unsigned y = 0; y < 32; ++y)
        for (unsigned x = 0; x < 32; ++x) {
            const auto dx = (float(x) + .25f) / 32.f - .5f, dy = (float(y) + .75f) / 32.f - .5f;
            const auto length = std::sqrt(dx * dx + dy * dy + 1.f);
            std::array ray{0.f, 0.f, 2.f, 0.f, dx / length, dy / length, -1.f / length, 10.f};
            std::array<std::uint32_t, 6> hit{}, retry{};
            cpu::detail::trace_ray(&invocation, 0, ray.data(), 255u, 0u, hit.data());
            check(hit[0] == 1u, "wide plane did not produce its first hit");
            ray[3] = std::nextafter(std::bit_cast<float>(hit[1]), INFINITY);
            for (unsigned any_hit = 0; any_hit < 2; ++any_hit) {
                cpu::detail::trace_ray(&invocation, 0, ray.data(), 255u, any_hit, retry.data());
                check(retry[0] == 0u, "advancing one ULP repeated a rejected triangle");
            }
        }
}
} // namespace

int main(int argc, char **argv) {
    vector_width = argc > 1 ? std::stoul(argv[1]) : 0;
    using namespace runes::tests::ray;
    const auto create_device = [] { return runes::tests::create_cpu_device({.worker_threads = 4}, vector_width); };
    const char *stage = "shared ray queries";
    try {
        auto device = require(create_device());
        auto accel = scene(device);
        numeric_queries(device, accel);
        many_resources(device, accel);
        snapshots(device, accel);
        loop_exits(device, accel);
        loop_result_reset(device, accel);
        streams_and_lifetime(device);
        invalid_resources(device, accel, create_device);
        // The common GPU endpoint cases demand strict one-ULP separation.
        // Keep those tests unchanged for their backends; CPU exercises its
        // documented native intervals and retry progress below instead.
        stage = "offset plane queries";
        offset_plane_queries();
        stage = "packet queries";
        packet_queries();
        stage = "split packets";
        split_packets();
        stage = "divergent packets";
        divergent_packets();
        stage = "private ray state";
        private_ray_state();
        stage = "singleton acceleration";
        singleton_accel();
        stage = "randomized mesh";
        randomized_mesh();
        stage = "build-input snapshot";
        build_input_snapshot();
        stage = "closest-hit retry progress";
        closest_retry_progress();
        return 0;
    } catch (const std::exception &e) {
        std::cerr << stage << ": " << e.what() << '\n';
        return 1;
    }
}
