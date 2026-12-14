#include "../common/ray_test_cases.hpp"
#include "../common/artifact_snapshot.hpp"
#include "../common/curve_test_cases.hpp"
#include "raytracing/curve_data.hpp"
#include <cstdlib>
#if defined(RUNES_CURVE_METAL)
#include <runes/backends/metal.hpp>
namespace runes::tests {
raytracing::Device partitioned_metal_device(Device &);
void verify_legacy_metal_ray_shader(Device &);
void check_metal_partitions(const raytracing::Geometry &, const raytracing::Accel &);
} // namespace runes::tests
#elif defined(RUNES_CURVE_VULKAN)
#include <runes/backends/vulkan.hpp>
#include "backends/vulkan/vulkan_ray_device.hpp"
#include "backends/vulkan/vulkan_ray_resource.hpp"
#else
#include <runes/backends/cpu.hpp>
#endif

// Win32 headers pulled in by Vulkan define near as an empty macro.
// Keep calls to the ray test helper from becoming comma expressions.
#ifdef near
#undef near
#endif

using namespace runes;
using namespace runes::tests::ray;

namespace {
auto compile_curve_test(Device &device, const auto &kernel) {
    auto pipeline = device.compile(kernel);
    if (!pipeline && !pipeline.error().generated_source.empty())
        runes::tests::artifact_snapshot("curve-compilation-error", pipeline.error().generated_source);
    return require(std::move(pipeline));
}
void embree_cases(Device &device, raytracing::Device &rt) {
    namespace cases = tests::curves;
    const std::array reference{
#include "../common/curve_embree_reference.inc"
    };
    static_assert(reference.size() == cases::geometry_count * cases::samples);
    std::array<raytracing::Instance, cases::geometry_count * 2> instances;
    for (unsigned i = 0; i != cases::geometry_count; ++i) {
        auto geometry = require(rt.create_bspline_curves(cases::controls(i), std::array{0u}, cases::orientation(i)));
        instances[i].mesh = instances[i + cases::geometry_count].mesh = geometry;
    }
    const float4x4 affine{
        {float4{1.8f, .2f, .1f, 0}, float4{.3f, .8f, .1f, 0}, float4{.4f, -.1f, 1.5f, 0}, float4{3, -2, 1, 1}}};
    for (unsigned i = 0; i != instances.size(); ++i) {
        instances[i].mask = 1u << i;
        if (i >= cases::geometry_count)
            instances[i].object_to_world = affine;
    }
    auto scene = require(rt.create_accel(instances));
    std::vector<float4> origins, directions;
    std::vector<std::uint32_t> masks;
    for (unsigned i = 0; i != instances.size(); ++i)
        for (unsigned sample = 0; sample != cases::samples; ++sample) {
            const auto o = cases::origin(i % cases::geometry_count, sample);
            float4 world_o{0, 0, 0, 0}, world_d{0, 0, 0, 10};
            const auto &transform = instances[i].object_to_world;
            for (unsigned a = 0; a != 3; ++a) {
                world_o[a] = transform.columns[3][a];
                for (unsigned b = 0; b != 3; ++b) {
                    world_o[a] += transform.columns[b][a] * o[b];
                    world_d[a] += transform.columns[b][a] * cases::direction[b];
                }
            }
            origins.push_back(world_o);
            directions.push_back(world_d);
            masks.push_back(1u << i);
        }
    auto o = require(device.create_buffer<float4>(std::span{origins}));
    auto d = require(device.create_buffer<float4>(std::span{directions}));
    auto m = require(device.create_buffer<std::uint32_t>(std::span{masks}));
    auto values = device.create_buffer<float4>(origins.size());
    auto ids = device.create_buffer<uint3>(origins.size());
    Kernel1D kernel = [](AccelRef accel, BufferRead<float4> origin, BufferRead<float4> direction,
                         BufferRead<std::uint32_t> mask, BufferWrite<float4> out, BufferWrite<uint3> ids) {
        const auto i = dispatch_id().x;
        const auto ray = unpack(origin.read(i), direction.read(i));
        const auto hit = accel.trace_closest(ray, mask.read(i));
        write_hit(hit, accel.occluded(ray, mask.read(i)), i, out, ids);
    };
    auto pipeline = compile_curve_test(device, kernel);
    CommandEncoder commands;
    require(commands.dispatch(pipeline(scene, o, d, m, values, ids), static_cast<std::uint32_t>(origins.size())));
    require(require(device.submit(std::move(commands))).wait());
    const auto actual = require(values.download());
    const auto actual_ids = require(ids.download());
    bool valid = true;
    for (unsigned i = 0; i != origins.size(); ++i) {
        const auto expected = reference[i % reference.size()];
        const bool hit = expected[3] != 0.f;
        const uint3 expected_ids{hit ? 1u : 0u, hit ? i / cases::samples : 0xffffffffu, hit ? 0u : 0xffffffffu};
        if (actual_ids[i] != expected_ids) {
            valid = false;
            std::cerr << "Embree curve identity mismatch at ray " << i << '\n';
        }
        for (unsigned a = 0; a != 4; ++a)
            if (!std::isfinite(actual[i][a]) || std::abs(actual[i][a] - expected[a]) > 3e-5f) {
                valid = false;
                std::cerr << "Embree curve ray " << i << " component " << a << ": actual=" << actual[i][a]
                          << ", expected=" << expected[a] << '\n';
            }
    }
    check(valid, "native curved/twisted/affine Embree comparisons failed");
}
void analytic_cases(Device &device, raytracing::Device &rt) {
    // Source radius is linear: r(u)=0.2+0.1u; center is (0,u-1,0).
    // These expected intersections are analytic, independent of the GPU solver.
    auto scene = [&] {
        const std::array p{float4{0, -2, 0, .1f}, float4{0, -1, 0, .2f}, float4{0, 0, 0, .3f}, float4{0, 1, 0, .4f}};
        const std::array n{float3{0, 0, 1}, float3{0, 0, 1}, float3{0, 0, 1}, float3{0, 0, 1}};
        const std::array segments{0u};
        auto round = require(rt.create_bspline_curves(p, segments));
        auto ribbon = require(rt.create_bspline_curves(p, segments, n));
        const std::array vertices{float3{-10, -10, 1}, float3{10, -10, 1}, float3{0, 10, 1}};
        const std::array indices{0u, 1u, 2u};
        auto vb = require(device.create_buffer<float3>(std::span{vertices}, BufferUsage::acceleration_build_input));
        auto ib =
            require(device.create_buffer<std::uint32_t>(std::span{indices}, BufferUsage::acceleration_build_input));
        auto triangle = require(rt.create_mesh(vb, ib));
        std::array<raytracing::Instance, 4> instances;
        instances[0].mesh = round;
        instances[0].mask = 1;
        instances[1].mesh = ribbon;
        instances[1].mask = 2;
        instances[2].mesh = triangle;
        instances[2].mask = 4;
        auto thin = p;
        for (auto &point : thin) point[3] = .001f;
        instances[3].mesh = require(rt.create_bspline_curves(thin, segments));
        instances[3].mask = 8;
        return require(rt.create_accel(instances));
    }(); // All input buffers, normals and geometry handles expire here.
    std::vector<float4> origins, directions, expected;
    std::vector<std::uint32_t> masks;
    std::vector<uint3> expected_ids;
    const auto add = [&](float x, float y, float minimum, float maximum, std::uint32_t mask, bool hit,
                         std::uint32_t instance, float distance, float u, float v = 0.f, float z = 3.f,
                         float dz = -2.f) {
        origins.push_back({x, y, z, minimum});
        directions.push_back({0, 0, dz, maximum});
        masks.push_back(mask);
        expected.push_back({distance, hit ? u : 0.f, hit ? v : 0.f, hit ? 1.f : 0.f});
        expected_ids.push_back({hit ? 1u : 0u, hit ? instance : 0xffffffffu, hit ? 0u : 0xffffffffu});
    };
    for (float u : {0.f, .125f, .5f, .875f, 1.f}) {
        const auto radius = .2f + .1f * u, y = u - 1.f;
        add(0, y, 0, 10, 1, true, 0, (3.f - radius) * .5f, u);
        const auto x = .999f * radius;
        add(x, y, 0, 10, 1, true, 0, (3.f - std::sqrt(radius * radius - x * x)) * .5f, u);
        add(1.001f * radius, y, 0, 10, 1, false, 0, 10, 0);
        add(-.4f * radius, y, 0, 10, 2, true, 1, 1.5f, u, .7f);
        add(1.01f * radius, y, 0, 10, 2, false, 0, 10, 0);
    }
    add(0, -.5f, 1.5f, 10, 1, true, 0, 1.625f, .5f);
    add(0, -.5f, 0, 10, 2, true, 1, 1.5f, .5f, .5f, -3.f, 2.f);
    add(0, -.5f, 0, 1.3749f, 1, false, 0, 1.3749f, 0);
    add(0, -.5f, 0, 10, 7, true, 2, 1.f, .2625f, .475f);
    // At distance 8 the squared radius is smaller than one ULP of the squared distance.
    add(0, -.5f, 0, 10, 8, true, 3, 7.999f, .5f, 0.f, 8.f, -1.f);
    add(.0006f, -.23f, 8, 10, 8, true, 3, 8.0008f, .77f, 0.f, 8.f, -1.f);
    add(.00101f, -.5f, 0, 10, 8, false, 0, 10.f, 0.f, 0.f, 8.f, -1.f);
    add(0, -.5f, 0, 7.9989f, 8, false, 0, 7.9989f, 0.f, 0.f, 8.f, -1.f);
    auto o = require(device.create_buffer<float4>(std::span{origins}));
    auto d = require(device.create_buffer<float4>(std::span{directions}));
    auto m = require(device.create_buffer<std::uint32_t>(std::span{masks}));
    auto values = device.create_buffer<float4>(origins.size());
    auto ids = device.create_buffer<uint3>(origins.size());
    Kernel1D kernel = [](AccelRef accel, BufferRead<float4> origin, BufferRead<float4> direction,
                         BufferRead<std::uint32_t> mask, BufferWrite<float4> out, BufferWrite<uint3> ids) {
        const auto i = dispatch_id().x;
        const auto ray = unpack(origin.read(i), direction.read(i));
        const auto hit = accel.trace_closest(ray, mask.read(i));
        write_hit(hit, accel.occluded(ray, mask.read(i)), i, out, ids);
    };
    auto pipeline = compile_curve_test(device, kernel);
    CommandEncoder commands;
    require(commands.dispatch(pipeline(scene, o, d, m, values, ids), static_cast<std::uint32_t>(origins.size())));
    require(require(device.submit(std::move(commands))).wait());
    const auto actual = require(values.download());
    const auto actual_ids = require(ids.download());
    bool valid = true;
    for (std::size_t i = 0; i != origins.size(); ++i) {
        if (actual_ids[i] != expected_ids[i]) {
            valid = false;
            std::cerr << "analytic curve identity mismatch at ray " << i << ": actual=" << actual_ids[i][0] << ','
                      << actual_ids[i][1] << ',' << actual_ids[i][2] << '\n';
        }
        for (unsigned a = 0; a != 4; ++a) {
            if (a == 0 && masks[i] == 1 && expected_ids[i][0] && std::abs(origins[i][0]) > 0.f) {
                // Near tangency, distance is ill-conditioned. Test the analytic
                // radial residual (2e-5 of the radius) and the entry-root side
                // instead, with the same criterion on all three backends.
                const float radius = .2f + .1f * (origins[i][1] + 1.f);
                const float z = origins[i][2] + actual[i][0] * directions[i][2];
                const float radial = std::sqrt(origins[i][0] * origins[i][0] + z * z);
                if (!std::isfinite(radial) || std::abs(radial - radius) > 2e-5f * radius || z < 0.f) {
                    valid = false;
                    std::cerr << "near-tangent radial residual failed at ray " << i << '\n';
                }
                continue;
            }
            if (!std::isfinite(actual[i][a]) || std::abs(actual[i][a] - expected[i][a]) > 2e-5f) {
                valid = false;
                std::cerr << "analytic curve ray " << i << " component " << a << ": actual=" << actual[i][a]
                          << ", expected=" << expected[i][a] << '\n';
            }
        }
    }
    check(valid, "analytic curve comparisons failed");
}
void partition_identity_cases(Device &device, raytracing::Device &rt) {
    std::vector<float3> vertices;
    std::vector<std::uint32_t> indices;
    for (unsigned primitive = 0; primitive != 7; ++primitive) {
        const float x = 2.f * primitive;
        vertices.insert(vertices.end(), {float3{x, 0, 0}, float3{x + 1, 0, 0}, float3{x, 1, 0}});
        for (unsigned v = 0; v != 3; ++v)
            indices.push_back(primitive * 3 + v);
    }
    auto vb = require(device.create_buffer<float3>(std::span{vertices}, BufferUsage::acceleration_build_input));
    auto ib = require(device.create_buffer<std::uint32_t>(std::span{indices}, BufferUsage::acceleration_build_input));
    auto mesh = require(rt.create_mesh(vb, ib));
    std::array<raytracing::Instance, 5> instances;
    for (unsigned i = 0; i != instances.size(); ++i) {
        instances[i].mesh = mesh;
        instances[i].mask = 1u << i;
        instances[i].object_to_world.columns[3][2] = float(i);
    }
    auto scene = require(rt.create_accel(instances));
    auto values = device.create_buffer<float4>(35);
    auto ids = device.create_buffer<uint3>(35);
    Kernel1D kernel = [](AccelRef accel, BufferWrite<float4> out, BufferWrite<uint3> ids) {
        const auto i = dispatch_id().x;
        const Ray ray{dsl::make_float3(2.f * cast<float>(i % 7u) + .25f, .25f, 10.f), float3{0, 0, -2}, 0.f, 10.f};
        const auto hit = accel.trace_closest(ray, 1u << (i / 7u));
        write_hit(hit, accel.occluded(ray, 1u << (i / 7u)), i, out, ids);
    };
    auto pipeline = compile_curve_test(device, kernel);
    CommandEncoder commands;
    require(commands.dispatch(pipeline(scene, values, ids), 35u));
    require(require(device.submit(std::move(commands))).wait());
    const auto actual = require(values.download());
    const auto actual_ids = require(ids.download());
    for (unsigned i = 0; i != 35; ++i) {
        check(actual_ids[i] == uint3{1u, i / 7, i % 7}, "partition changed global instance/primitive IDs");
        near(actual[i][0], (10.f - float(i / 7)) * .5f, "partition triangle distance");
        near(actual[i][1], .25f, "partition triangle u");
        near(actual[i][2], .25f, "partition triangle v");
        near(actual[i][3], 1.f, "partition triangle occlusion");
    }
}
} // namespace

int main(int argc, char **argv) {
    try {
#if defined(RUNES_CURVE_METAL)
        auto device = require(metal::create_device());
        tests::verify_legacy_metal_ray_shader(device);
#elif defined(RUNES_CURVE_VULKAN)
        auto device = require(vulkan::create_device({.validation = std::getenv("RUNES_VULKAN_VALIDATION") != nullptr}));
#else
        auto device = require(cpu::create_device());
#endif
        auto rt = require(raytracing::create_device(device));
        const bool partitioned = argc == 2 && std::string_view{argv[1]} == "--partitioned";
#if defined(RUNES_CURVE_VULKAN)
        if (partitioned)
            rt = raytracing::Device{std::make_shared<vulkan::detail::RayTracingDevice>(
                std::dynamic_pointer_cast<vulkan::detail::VulkanDevice>(device.implementation()),
                raytracing::detail::BuildLimits{1, 2})};
#elif defined(RUNES_CURVE_METAL)
        if (partitioned)
            rt = tests::partitioned_metal_device(device);
#else
        (void)partitioned;
#endif
        const std::array controls{float4{0, -2, 0, .25f}, float4{0, -1, 0, .25f}, float4{0, 0, 0, .25f},
                                  float4{0, 1, 0, .25f}, float4{0, 2, 0, .25f}};
        const std::array segments{0u, 1u};
        auto curve = require(rt.create_bspline_curves(controls, segments));
#if defined(RUNES_CURVE_VULKAN)
        if (partitioned)
            check(std::static_pointer_cast<vulkan::detail::VulkanAccelerationStructure>(curve.state())->children.size() == 2,
                  "lowered primitive limit did not create two native curve parts");
#endif
        const auto bezier = raytracing::detail::bezier_span(std::span<const float4, 4>{controls.data(), 4});
        near(bezier[0][1], -1, "B-spline first endpoint");
        near(bezier[3][1], 0, "B-spline last endpoint");
        for (const auto &p : bezier)
            near(p[3], .25f, "radius basis conversion");
        auto bad = controls;
        bad[0][3] = -.1f;
        check(!rt.create_bspline_curves(bad, segments), "negative radius accepted");
        bad = controls;
        bad[0][0] = std::numeric_limits<float>::quiet_NaN();
        check(!rt.create_bspline_curves(bad, segments), "NaN curve accepted");
        check(!rt.create_bspline_curves(controls, std::array{2u}), "out-of-range control index accepted");
        std::array<raytracing::Instance, 3> instances;
        for (auto &i : instances)
            i.mesh = curve;
        instances[0].mask = 1;
        instances[1].mask = 2;
        instances[1].object_to_world.columns[3][2] = 1.f;
        instances[2].mask = 4;
        instances[2].object_to_world.columns[0][0] = 2.f;
        instances[2].object_to_world.columns[2][2] = 3.f;
        instances[2].object_to_world.columns[3][0] = 4.f;
        auto accel = require(rt.create_accel(instances));
#if defined(RUNES_CURVE_VULKAN)
        if (partitioned)
            check(std::static_pointer_cast<vulkan::detail::VulkanAccelerationStructure>(accel.state())->groups.size() == 3,
                  "lowered instance limit did not create three native scene parts");
#elif defined(RUNES_CURVE_METAL)
        if (partitioned)
            tests::check_metal_partitions(curve, accel);
#endif
        const std::array origins{float4{0, -.5f, 3, 0}, float4{0, .5f, 3, 0},   float4{0, -.5f, 3, 0},
                                 float4{0, -.5f, 3, 0}, float4{1, -.5f, 3, 0},  float4{4, -.5f, 3, 0},
                                 float4{0, -.5f, 3, 0}, float4{0, -.5f, 3, 1.f}};
        const std::array masks{1u, 1u, 3u, 0u, 255u, 4u, 255u, 3u};
        const std::array limits{10.f, 10.f, 10.f, 10.f, 10.f, 10.f, .8f, 10.f};
        const std::array expected_t{1.375f, 1.375f, .875f, 10.f, 10.f, 1.125f, .8f, 1.125f};
        constexpr auto miss = 0xffffffffu;
        const std::array expected_ids{uint3{1, 0, 0},       uint3{1, 0, 1}, uint3{1, 1, 0},       uint3{0, miss, miss},
                                      uint3{0, miss, miss}, uint3{1, 2, 0}, uint3{0, miss, miss}, uint3{1, 1, 0}};
        auto os = require(device.create_buffer<float4>(std::span{origins}));
        auto ms = require(device.create_buffer<std::uint32_t>(std::span{masks}));
        auto ts = require(device.create_buffer<float>(std::span{limits}));
        auto values = device.create_buffer<float4>(origins.size());
        auto ids = device.create_buffer<uint3>(origins.size());
        Kernel1D kernel = [&](BufferRead<float4> o, BufferRead<std::uint32_t> m, BufferRead<float> t,
                              BufferWrite<float4> v, BufferWrite<uint3> i) {
            const auto index = dispatch_id().x;
            const auto ray = unpack(o.read(index), dsl::make_float4(0.f, 0.f, -2.f, t.read(index)));
            const auto hit = accel->trace_closest(ray, m.read(index));
            write_hit(hit, accel->occluded(ray, m.read(index)), index, v, i);
        };
        auto pipeline = compile_curve_test(device, kernel);
        CommandEncoder commands;
        require(commands.dispatch(pipeline(os, ms, ts, values, ids), origins.size()));
        require(require(device.submit(std::move(commands))).wait());
        const auto actual = require(values.download());
        const auto actual_ids = require(ids.download());
        for (unsigned i = 0; i != origins.size(); ++i) {
            if (actual_ids[i] != expected_ids[i])
                throw std::runtime_error{"curve hit identity mismatch at ray " + std::to_string(i) +
                                         ": actual=" + std::to_string(actual_ids[i][0]) + "," +
                                         std::to_string(actual_ids[i][1]) + "," + std::to_string(actual_ids[i][2])};
            near(actual[i][0], expected_t[i], "curve distance");
            near(actual[i][3], float(expected_ids[i][0]), "curve occlusion");
            if (expected_ids[i][0])
                near(actual[i][1], .5f, "curve parameter");
        }
        analytic_cases(device, rt);
        embree_cases(device, rt);
        partition_identity_cases(device, rt);
        std::cout << "round/ribbon B-spline distances, endpoints, near-tangency, masks, transforms, mixed geometry and "
                     "ownership plus 136 curved/twisted/affine Embree references passed\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
