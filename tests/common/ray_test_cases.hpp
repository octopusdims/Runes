#include "recording.hpp"
#pragma once

#include <runes/dsl.hpp>
#include <runes/raytracing.hpp>
#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

namespace runes::tests::ray {
inline void check(bool condition, const char *message) {
    if (!condition) { throw std::runtime_error{message}; }
}
template<typename T> T require(std::expected<T, Error> value) {
    if (!value) { throw std::runtime_error{value.error().describe()}; }
    return std::move(*value);
}
inline void require(std::expected<void, Error> value) {
    if (!value) { throw std::runtime_error{value.error().describe()}; }
}
inline void near(float actual, float expected, const char *message) {
    if (!std::isfinite(actual) || std::abs(actual - expected) > 2e-5f) {
        throw std::runtime_error{std::string{message} + ": actual=" + std::to_string(actual) +
                                 ", expected=" + std::to_string(expected)};
    }
}

inline raytracing::Accel scene(Device &device) {
    const std::array vertices{float3{0.f, 0.f, 0.f}, float3{1.f, 0.f, 0.f}, float3{0.f, 1.f, 0.f},
                             float3{2.f, 0.f, 0.f}, float3{3.f, 0.f, 0.f}, float3{2.f, 1.f, 0.f}};
    const std::array indices{0u, 1u, 2u, 3u, 4u, 5u};
    auto v = require(device.create_buffer<float3>(std::span{vertices}, BufferUsage::acceleration_build_input));
    auto i = require(device.create_buffer<std::uint32_t>(std::span{indices}, BufferUsage::acceleration_build_input));
    auto rt = require(raytracing::create_device(device));
    auto mesh = require(rt.create_mesh(v, i));
    std::array<raytracing::Instance, 4> instances;
    for (auto &instance : instances) { instance.mesh = mesh; }
    instances[0].mask = 1u;
    instances[1].mask = 2u;
    instances[1].object_to_world.columns[3][2] = 1.f;
    instances[2].mask = 4u;
    instances[2].object_to_world.columns[0][0] = 2.f;
    instances[2].object_to_world.columns[1][1] = 3.f;
    instances[2].object_to_world.columns[3] = float4{5.f, 0.f, -1.f, 1.f};
    instances[3].mask = 8u;
    // Rotate 90 degrees around Y, then translate along X.
    instances[3].object_to_world = float4x4{{float4{0.f, 0.f, -1.f, 0.f},
        float4{0.f, 1.f, 0.f, 0.f}, float4{1.f, 0.f, 0.f, 0.f}, float4{-5.f, 0.f, 0.f, 1.f}}};
    return require(rt.create_accel(instances));
    // Vertex/index buffers and mesh handles die here; the immutable TLAS retains its BLAS.
}

inline Ray unpack(const Float4 &origin, const Float4 &direction) {
    const Value<float4> o = origin, d = direction;
    return {dsl::make_float3(dsl::extract<0>(o), dsl::extract<1>(o), dsl::extract<2>(o)),
            dsl::make_float3(dsl::extract<0>(d), dsl::extract<1>(d), dsl::extract<2>(d)),
            dsl::extract<3>(o), dsl::extract<3>(d)};
}
inline void write_hit(const Hit &hit, const Bool &blocked, const UInt &index,
               const BufferWrite<float4> &values, const BufferWrite<uint3> &ids) {
    const Value<float2> b = hit.barycentrics;
    values.write(index, dsl::make_float4(hit.t, dsl::extract<0>(b), dsl::extract<1>(b), cast<float>(blocked)));
    ids.write(index, dsl::make_uint3(cast<std::uint32_t>(hit.hit), hit.instance_index, hit.primitive_index));
}

inline void numeric_queries(Device &device, const raytracing::Accel &accel) {
    const std::array<float4, 11> origins{
        float4{.25f, .25f, 3.f, 0.f}, float4{.25f, .25f, 3.f, 0.f},
        float4{.25f, .25f, 3.f, 0.f}, float4{4.f, .25f, 3.f, 0.f},
        float4{.25f, .25f, 3.f, 0.f}, float4{.25f, .25f, 3.f, 1.1f},
        float4{.25f, .25f, 3.f, 0.f}, float4{2.25f, .25f, 3.f, 0.f},
        float4{.25f, .25f, -1.f, 0.f}, float4{5.5f, .75f, 3.f, 0.f},
        float4{-2.f, .25f, -.25f, 0.f}};
    const std::array<float4, 11> directions{
        float4{0.f, 0.f, -2.f, 10.f}, float4{0.f, 0.f, -2.f, 10.f},
        float4{0.f, 0.f, -2.f, 10.f}, float4{0.f, 0.f, -2.f, 10.f},
        float4{0.f, 0.f, -2.f, 10.f}, float4{0.f, 0.f, -2.f, 10.f},
        float4{0.f, 0.f, -2.f, .75f}, float4{0.f, 0.f, -2.f, 10.f},
        float4{0.f, 0.f, 2.f, 10.f}, float4{0.f, 0.f, -2.f, 10.f}, float4{-2.f, 0.f, 0.f, 10.f}};
    const std::array masks{255u, 1u, 0u, 255u, 0xffff0101u, 255u, 255u, 255u, 255u, 255u, 255u};
    const std::array expected_t{1.f, 1.5f, 10.f, 10.f, 1.5f, 1.5f, .75f, 1.f, .5f, 2.f, 1.5f};
    constexpr auto miss = 0xffffffffu;
    const std::array expected_ids{uint3{1u, 1u, 0u}, uint3{1u, 0u, 0u}, uint3{0u, miss, miss},
        uint3{0u, miss, miss}, uint3{1u, 0u, 0u}, uint3{1u, 0u, 0u}, uint3{0u, miss, miss},
        uint3{1u, 1u, 1u}, uint3{1u, 0u, 0u}, uint3{1u, 2u, 0u}, uint3{1u, 3u, 0u}};
    auto o = require(device.create_buffer<float4>(std::span{origins}));
    auto d = require(device.create_buffer<float4>(std::span{directions}));
    auto m = require(device.create_buffer<std::uint32_t>(std::span{masks}));
    auto values = device.create_buffer<float4>(origins.size());
    auto ids = device.create_buffer<uint3>(origins.size());
    Kernel1D kernel = [](AccelRef scene, BufferRead<float4> origin, BufferRead<float4> direction,
                         BufferRead<std::uint32_t> mask, BufferWrite<float4> out, BufferWrite<uint3> ids) {
        const auto index = dispatch_id().x;
        const auto ray = unpack(origin.read(index), direction.read(index));
        const auto hit = scene.trace_closest(ray, mask.read(index));
        write_hit(hit, occluded(scene, ray, mask.read(index)), index, out, ids);
    };
    auto pipeline = require(device.compile(kernel));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(accel, o, d, m, values, ids), static_cast<std::uint32_t>(origins.size()), 8u));
    require(require(device.submit(std::move(commands))).wait());
    const auto actual_values = require(values.download());
    const auto actual_ids = require(ids.download());
    for (std::size_t index = 0; index < origins.size(); ++index) {
        if (actual_ids[index] != expected_ids[index]) {
            throw std::runtime_error{"hit IDs mismatch at ray " + std::to_string(index) +
                ": actual=" + std::to_string(actual_ids[index][0]) + "," + std::to_string(actual_ids[index][1]) +
                "," + std::to_string(actual_ids[index][2])};
        }
        near(actual_values[index][0], expected_t[index], "parametric hit distance");
        near(actual_values[index][1], expected_ids[index][0] ? .25f : 0.f, "barycentric vertex 1");
        near(actual_values[index][2], expected_ids[index][0] ? .25f : 0.f, "barycentric vertex 2");
        near(actual_values[index][3], static_cast<float>(expected_ids[index][0]), "occlusion result");
    }
}

inline void snapshots(Device &device, const raytracing::Accel &accel) {
    Callable<Hit(Ray)> closest = [accel](Ray ray) { return accel->trace_closest(ray); };
    Callable<Hit(AccelRef, Ray)> resource_closest = [](AccelRef scene, Ray ray) {
        return scene.trace_closest(ray);
    };
    Kernel1D kernel = [accel, closest, resource_closest](BufferWrite<float4> values, BufferWrite<uint3> ids) {
        Var<float3> origin = float3{.25f, .25f, 3.f};
        const auto current_ray = [&] { return Ray{origin.load(), float3{0.f, 0.f, -2.f}, 0.f, 10.f}; };
        const auto saved = closest(current_ray());
        origin.store(float3{4.f, .25f, 3.f});
        const auto miss = resource_closest(accel, current_ray());
        write_hit(saved, accel->occluded(current_ray()), def(0u), values, ids);
        write_hit(miss, saved.hit, def(1u), values, ids);
        for_(4u, [&](UInt i) {
            if_else((i & 1u) == 0u, [&] { origin.store(float3{.25f, .25f, 3.f}); },
                                      [&] { origin.store(float3{4.f, .25f, 3.f}); });
            const auto hit = closest(current_ray());
            write_hit(hit, accel->occluded(current_ray()), i + 2u, values, ids);
        });
        if_(def(false), [&] { write_hit(closest(current_ray()), def(true), def(0u), values, ids); });
        write_hit(saved, saved.hit, def(6u), values, ids);
    };
    check(!kernel.build_error() && runes::tests::bindings(kernel).size() == 1u,
          "captured trace recording/dedup failed");
    auto pipeline = require(device.compile(kernel));
    auto values = device.create_buffer<float4>(7u);
    auto ids = device.create_buffer<uint3>(7u);
    CommandEncoder commands;
    require(commands.dispatch(pipeline(values, ids), 1u, 1u));
    require(require(device.submit(std::move(commands))).wait());
    const auto result = require(values.download());
    const auto indices = require(ids.download());
    for (std::size_t i = 0; i < result.size(); ++i) {
        const bool hit = i == 0u || i == 2u || i == 4u || i == 6u;
        near(result[i][0], hit ? 1.f : 10.f, "query snapshot/loop hit distance");
        near(result[i][1], hit ? .25f : 0.f, "query snapshot/loop barycentric");
        check(indices[i] == (hit ? uint3{1u, 1u, 0u} : uint3{0u, 0xffffffffu, 0xffffffffu}),
              "query snapshot/loop IDs did not reset on miss");
    }
    near(result[0][3], 0.f, "later occlusion changed saved hit");
    near(result[1][3], 1.f, "saved hit flag was not retained");
}

inline void streams_and_lifetime(Device &device) {
    auto producer = require(device.create_stream());
    auto consumer = require(device.create_stream());
    auto intermediate = device.create_buffer<float>(1u);
    auto output = device.create_buffer<float>(1u);
    CommandEncoder query;
    {
        auto accel = scene(device);
        Kernel1D trace = [](AccelRef scene, BufferWrite<float> out) {
            out.write(0u, scene.trace_closest(Ray{float3{.25f, .25f, 3.f},
                float3{0.f, 0.f, -2.f}, 0.f, 10.f}).t);
        };
        auto pipeline = require(device.compile(trace));
        require(query.dispatch(pipeline(accel, intermediate), 1u, 1u));
    }
    // Encoded bindings retain both the pipeline and the TLAS after host handles die.
    const auto produced = require(producer.submit(std::move(query)));
    (void)require(consumer.wait(produced.event()));
    Kernel1D read = [](BufferRead<float> input, BufferWrite<float> out) { out.write(0u, input.read(0u) + 2.f); };
    auto pipeline = require(device.compile(read));
    CommandEncoder read_commands;
    require(read_commands.dispatch(pipeline(intermediate, output), 1u, 1u));
    auto result = require(read_commands.download(output));
    require(require(consumer.submit(std::move(read_commands))).wait());
    near(require(result.wait())[0], 3.f, "cross-stream event query visibility");
    require(produced.wait());
}

inline void loop_exits(Device &device, const raytracing::Accel &accel) {
    Kernel1D kernel = [](AccelRef scene, BufferWrite<float4> out) {
        Var<std::uint32_t> hits = 0u, blocked = 0u, iterations = 0u;
        Var<float> distance = 0.f;
        for_(3u, [&](UInt) {
            for_(6u, [&](UInt inner) {
                if_(inner == 0u, [&] { continue_(); });
                const auto hit = scene.trace_closest(Ray{float3{.25f, .25f, 3.f},
                    float3{0.f, 0.f, -2.f}, 0.f, 10.f});
                hits.store(hits.load() + (cast<std::uint32_t>(hit.hit)));
                if_(inner == 1u, [&] { continue_(); });
                if_(inner == 3u, [&] { break_(); });
                blocked.store(blocked.load() + (cast<std::uint32_t>(scene.occluded(Ray{float3{.25f, .25f, 3.f},
                    float3{0.f, 0.f, -2.f}, 0.f, 10.f}))));
                distance.store(distance.load() + (hit.t));
            });
            iterations.store(iterations.load() + (1u));
        });
        out.write(0u, dsl::make_float4(cast<float>(hits.load()), distance.load(), cast<float>(blocked.load()), cast<float>(iterations.load())));
    };
    auto pipeline = require(device.compile(kernel));
    auto out = device.create_buffer<float4>(1u);
    CommandEncoder commands;
    require(commands.dispatch(pipeline(accel, out), 1u));
    require(require(device.submit(std::move(commands))).wait());
    const auto result = require(out.download())[0];
    check(result[0] == 9.f && result[2] == 3.f && result[3] == 3.f,
          "trace continue/break/reentered loop results changed");
    near(result[1], 3.f, "trace loop accumulated hit distance");
}

template<typename DeviceFactory>
void invalid_resources(Device &device, const raytracing::Accel &accel, DeviceFactory &create_device) {
    auto rt = require(raytracing::create_device(device));
    auto ordinary_vertices = device.create_buffer<float3>(3u);
    auto ordinary_indices = device.create_buffer<std::uint32_t>(3u);
    check(!rt.create_mesh(ordinary_vertices, ordinary_indices), "ordinary buffers accepted as build inputs");
    auto vertices = device.create_buffer<float3>(3u, BufferUsage::acceleration_build_input);
    auto indices = device.create_buffer<std::uint32_t>(3u, BufferUsage::acceleration_build_input);
    check(!rt.create_mesh(Buffer<float3>{}, indices), "empty vertex handle accepted");
    check(!rt.create_mesh(vertices, Buffer<std::uint32_t>{}), "empty index handle accepted");
    check(!rt.create_mesh(device.create_buffer<float3>(0u, BufferUsage::acceleration_build_input), indices),
          "zero vertices accepted");
    check(!rt.create_mesh(vertices, device.create_buffer<std::uint32_t>(0u, BufferUsage::acceleration_build_input)),
          "zero indices accepted");
    check(!rt.create_mesh(vertices, device.create_buffer<std::uint32_t>(4u, BufferUsage::acceleration_build_input)),
          "incomplete triangle index triple accepted");
    check(!rt.create_accel({}), "empty TLAS accepted");
    std::array<raytracing::Instance, 1> empty_mesh{};
    check(!rt.create_accel(empty_mesh), "empty instance mesh accepted");
    std::array<raytracing::Instance, 1> instance{raytracing::Instance{
        .mesh = raytracing::TriangleMesh{accel.state()->children[0]}}};
    instance[0].mask = 256u;
    check(!rt.create_accel(instance), "instance visibility mask larger than eight bits accepted");
    instance[0].mask = 255u;
    instance[0].object_to_world.columns[0][0] = 0.f;
    check(!rt.create_accel(instance), "singular instance transform accepted");
    instance[0].object_to_world.columns[0][0] = 1.f;
    instance[0].object_to_world.columns[3][0] = std::numeric_limits<float>::infinity();
    check(!rt.create_accel(instance), "non-finite instance transform accepted");
    instance[0].object_to_world.columns[3][0] = 0.f;
    instance[0].object_to_world.columns[3][3] = 0.f;
    check(!rt.create_accel(instance), "non-affine instance transform accepted");
    Kernel1D kernel = [](AccelRef scene, BufferWrite<float> out) {
        out.write(0u, scene.trace_closest(Ray{float3{.25f, .25f, 3.f},
            float3{0.f, 0.f, -2.f}, 0.f, 10.f}).t);
    };
    auto pipeline = require(device.compile(kernel));
    auto out = device.create_buffer<float>(1u);
    CommandEncoder invalid;
    check(!invalid.dispatch(pipeline(raytracing::Accel{}, out), 1u), "empty acceleration binding accepted");
    CommandEncoder invalid_blas;
    check(!invalid_blas.dispatch(pipeline(raytracing::Accel{accel.state()->children[0]}, out), 1u),
          "triangle BLAS accepted as a query acceleration binding");
    Device foreign = require(create_device());
    check(!rt.create_mesh(foreign.create_buffer<float3>(3u, BufferUsage::acceleration_build_input), indices),
          "foreign vertex buffer accepted");
    check(!rt.create_mesh(vertices, foreign.create_buffer<std::uint32_t>(3u, BufferUsage::acceleration_build_input)),
          "foreign index buffer accepted");
    auto foreign_out = foreign.create_buffer<float>(1u);
    auto foreign_pipeline = require(foreign.compile(kernel));
    CommandEncoder cross_device;
    require(cross_device.dispatch(foreign_pipeline(accel, foreign_out), 1u));
    check(!foreign.submit(std::move(cross_device)), "foreign acceleration binding accepted at submission");
}

inline void semantic_edges(Device &device) {
    const std::array vertices{float3{0.f, 0.f, 0.f}, float3{1.f, 0.f, 0.f}, float3{0.f, 1.f, 0.f},
                             float3{2.f, 0.f, 0.f}, float3{3.f, 0.f, 0.f}, float3{2.f, 1.f, 0.f}};
    const std::array indices{0u, 1u, 2u, 3u, 4u, 5u};
    const std::array reversed{3u, 4u, 5u, 0u, 1u, 2u};
    auto v = require(device.create_buffer<float3>(std::span{vertices}, BufferUsage::acceleration_build_input));
    auto i = require(device.create_buffer<std::uint32_t>(std::span{indices}, BufferUsage::acceleration_build_input));
    auto r = require(device.create_buffer<std::uint32_t>(std::span{reversed}, BufferUsage::acceleration_build_input));
    auto rt = require(raytracing::create_device(device));
    auto mesh = require(rt.create_mesh(v, i));
    auto reordered = require(rt.create_mesh(v, r));
    std::array instances{raytracing::Instance{.mesh = mesh, .mask = 0u},
                         raytracing::Instance{.mesh = mesh, .mask = 0xffu},
                         raytracing::Instance{.mesh = reordered, .mask = 0x80u}};
    // The nearest geometry is invisible. The two visible BLAS disagree on primitive order.
    instances[0].object_to_world.columns[3][2] = 2.f;
    instances[2].object_to_world.columns[3][2] = 1.f;
    auto accel = require(rt.create_accel(instances));
    const float before_near = std::nextafter(1.f, 0.f), after_near = std::nextafter(1.f, 2.f);
    const float before_far = std::nextafter(1.5f, 0.f), after_far = std::nextafter(1.5f, 2.f);
    const std::array<float4, 16> origins{
        float4{.2f, .3f, 3.f, 0.f}, float4{.2f, .3f, 3.f, 0.f},
        float4{.2f, .3f, 3.f, 0.f}, float4{.2f, .3f, 3.f, 0.f},
        float4{.2f, .3f, 3.f, 0.f}, float4{.2f, .3f, 3.f, 0.f},
        float4{2.2f, .3f, 3.f, 0.f}, float4{2.2f, .3f, 3.f, 0.f},
        float4{.2f, .3f, 3.f, after_near}, float4{.2f, .3f, 3.f, after_far},
        float4{.2f, .3f, 3.f, 0.f}, float4{.2f, .3f, 3.f, 0.f},
        float4{.2f, .3f, 3.f, before_near}, float4{.2f, .3f, 3.f, before_far},
        float4{.2f, .3f, 3.f, 0.f}, float4{.2f, .3f, 3.f, 0.f}};
    const std::array<float, 16> limits{10.f, 10.f, 10.f, 10.f, 10.f, 10.f, 10.f, 10.f,
                                      10.f, 10.f, before_near, after_near, 10.f, 10.f, before_far, after_far};
    std::array<float4, 16> directions;
    for (std::size_t j = 0; j < directions.size(); ++j) { directions[j] = float4{0.f, 0.f, -2.f, limits[j]}; }
    const std::array masks{255u, 1u, 128u, 0u, 256u, 0xffffff80u, 255u, 1u,
                          128u, 255u, 255u, 255u, 255u, 1u, 1u, 1u};
    const std::array expected_t{1.f, 1.5f, 1.f, 10.f, 10.f, 1.f, 1.f, 1.5f,
                               1.5f, 10.f, before_near, 1.f, 1.f, 1.5f, before_far, 1.5f};
    constexpr auto miss = 0xffffffffu;
    const std::array expected_ids{uint3{1u, 2u, 1u}, uint3{1u, 1u, 0u}, uint3{1u, 2u, 1u},
        uint3{0u, miss, miss}, uint3{0u, miss, miss}, uint3{1u, 2u, 1u}, uint3{1u, 2u, 0u},
        uint3{1u, 1u, 1u}, uint3{1u, 1u, 0u}, uint3{0u, miss, miss}, uint3{0u, miss, miss},
        uint3{1u, 2u, 1u}, uint3{1u, 2u, 1u}, uint3{1u, 1u, 0u}, uint3{0u, miss, miss}, uint3{1u, 1u, 0u}};
    auto o = require(device.create_buffer<float4>(std::span{origins}));
    auto d = require(device.create_buffer<float4>(std::span{directions}));
    auto m = require(device.create_buffer<std::uint32_t>(std::span{masks}));
    auto values = device.create_buffer<float4>(origins.size());
    auto ids = device.create_buffer<uint3>(origins.size());
    Kernel1D kernel = [](AccelRef scene, BufferRead<float4> origin, BufferRead<float4> direction,
                         BufferRead<std::uint32_t> mask, BufferWrite<float4> out, BufferWrite<uint3> ids) {
        const auto index = dispatch_id().x;
        const auto ray = unpack(origin.read(index), direction.read(index));
        const auto hit = scene.trace_closest(ray, mask.read(index));
        write_hit(hit, scene.occluded(ray, mask.read(index)), index, out, ids);
    };
    auto pipeline = require(device.compile(kernel));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(accel, o, d, m, values, ids), static_cast<std::uint32_t>(origins.size()), 8u));
    require(require(device.submit(std::move(commands))).wait());
    const auto actual_values = require(values.download());
    const auto actual_ids = require(ids.download());
    for (std::size_t j = 0; j < origins.size(); ++j) {
        if (actual_ids[j] != expected_ids[j]) {
            throw std::runtime_error{"semantic edge IDs mismatch at ray " + std::to_string(j)};
        }
        near(actual_values[j][0], expected_t[j], "interval edge hit distance");
        if (!expected_ids[j][0]) {
            check(actual_values[j][0] == limits[j], "miss did not preserve the exact input t_max");
        }
        near(actual_values[j][1], expected_ids[j][0] ? .2f : 0.f, "asymmetric barycentric vertex 1");
        near(actual_values[j][2], expected_ids[j][0] ? .3f : 0.f, "asymmetric barycentric vertex 2");
        near(actual_values[j][3], static_cast<float>(expected_ids[j][0]), "masked interval occlusion");
    }
}

inline void loop_result_reset(Device &device, const raytracing::Accel &accel) {
    Kernel1D kernel = [](AccelRef scene, BufferWrite<float4> values, BufferWrite<uint3> ids) {
        Var<float3> origin = float3{.2f, .3f, 3.f};
        Var<float> t_max = 10.f;
        const auto current_ray = [&] { return Ray{origin.load(), float3{0.f, 0.f, -2.f}, 0.f, t_max.load()}; };
        const auto saved = scene.trace_closest(current_ray());
        for_(6u, [&](UInt i) {
            // A single query anchor alternates hits and misses with a fresh interval each iteration.
            t_max.store(cast<float>(i + 2u));
            if_else((i & 1u) == 0u, [&] { origin.store(float3{.2f, .3f, 3.f}); },
                                      [&] { origin.store(float3{4.f, .3f, 3.f}); });
            const auto hit = scene.trace_closest(current_ray());
            write_hit(hit, scene.occluded(current_ray()), i, values, ids);
        });
        write_hit(saved, saved.hit, def(6u), values, ids);
    };
    auto pipeline = require(device.compile(kernel));
    auto values = device.create_buffer<float4>(7u);
    auto ids = device.create_buffer<uint3>(7u);
    CommandEncoder commands;
    require(commands.dispatch(pipeline(accel, values, ids), 1u, 1u));
    require(require(device.submit(std::move(commands))).wait());
    const auto actual_values = require(values.download());
    const auto actual_ids = require(ids.download());
    for (std::size_t i = 0; i < actual_values.size(); ++i) {
        const bool hit = (i & 1u) == 0u;
        const auto expected_ids = hit ? uint3{1u, 1u, 0u} : uint3{0u, 0xffffffffu, 0xffffffffu};
        check(actual_ids[i] == expected_ids, "loop query did not reset hit IDs");
        near(actual_values[i][0], hit ? 1.f : static_cast<float>(i + 2u), "loop query did not reset miss t_max");
        near(actual_values[i][1], hit ? .2f : 0.f, "loop query did not reset first barycentric");
        near(actual_values[i][2], hit ? .3f : 0.f, "loop query did not reset second barycentric");
        near(actual_values[i][3], hit ? 1.f : 0.f, "loop query did not reset occlusion");
    }
}

inline void many_resources(Device &device, const raytracing::Accel &accel) {
    std::vector<Buffer<float>> weights;
    for (unsigned i = 0; i < 30u; ++i) {
        const std::array value{static_cast<float>(i + 1u)};
        weights.push_back(require(device.create_buffer<float>(std::span{value})));
    }
    Kernel1D kernel = [weights](AccelRef scene, BufferWrite<float> output) {
        Var<float> sum = 0.f;
        for (const auto &weight : weights) { sum.store(sum.load() + (weight->read(0u))); }
        Ray ray{float3{.25f, .25f, 3.f}, float3{0.f, 0.f, -2.f}, 0.f, 10.f};
        output.write(0u, scene.trace_closest(ray).t + sum.load());
        output.write(1u, cast<float>(scene.occluded(ray)));
    };
    check(!kernel.build_error() && runes::tests::executable(kernel).parameters.size() == 32u,
          "high-resource ray kernel did not record 32 bindings");
    auto output = device.create_buffer<float>(2u);
    auto compiled = device.compile(kernel);
    if (!compiled && device.implementation()->kind() == rhi::BackendKind::metal &&
        compiled.error().code == ErrorCode::unsupported &&
        compiled.error().message ==
            "compute resources exceed direct Metal bindings and require Tier 2 argument buffers") {
        std::cerr << "Skipping high-resource ray subcase: " << compiled.error().describe() << '\n';
        return;
    }
    auto pipeline = require(std::move(compiled));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(accel, output), 1u, 1u));
    require(require(device.submit(std::move(commands))).wait());
    const auto actual = require(output.download());
    near(actual[0], 466.f, "high-resource acceleration binding or captured weights");
    near(actual[1], 1.f, "high-resource acceleration occlusion query");
}

template<typename DeviceFactory>
int run(const char *backend, DeviceFactory create_device) {
    try {
        auto device = create_device();
        if (!device) {
            std::cerr << device.error().describe() << '\n';
            return device.error().code == ErrorCode::backend_unavailable ? 77 : 1;
        }
        if (!device->capabilities().ray_tracing) {
            std::cerr << backend << " hardware ray queries are unavailable\n";
            return 77;
        }
        auto accel = scene(*device);
        numeric_queries(*device, accel);
        many_resources(*device, accel);
        snapshots(*device, accel);
        loop_exits(*device, accel);
        semantic_edges(*device);
        loop_result_reset(*device, accel);
        streams_and_lifetime(*device);
        invalid_resources(*device, accel, create_device);
        std::cout << backend << " hardware ray query tests passed\n";
        return 0;
    } catch (const std::exception &error) { std::cerr << error.what() << '\n'; return 1; }
}
} // namespace runes::tests::ray
