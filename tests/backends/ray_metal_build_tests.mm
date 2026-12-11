#include <runes/backends/metal.hpp>
#include <runes/raytracing.hpp>
#include "backends/metal/metal_ray_device.hpp"
#include "backends/metal/metal_ray_limits.hpp"
#include "backends/metal/metal_ray_resource.hpp"
#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

using namespace runes;

namespace {

void check(bool condition, const char *message) {
    if (!condition) throw std::runtime_error{message};
}

template<typename T> T require(std::expected<T, Error> value) {
    if (!value) throw std::runtime_error{value.error().describe()};
    return std::move(*value);
}

void near(float actual, float expected, const char *message) {
    if (!std::isfinite(actual) || std::abs(actual - expected) > 2e-5f) {
        throw std::runtime_error{std::string{message} + ": " + std::to_string(actual)};
    }
}

raytracing::Device ray_device(const Device &device) {
    auto extension = require(metal::detail::create_metal_raytracing_extension(device.implementation()));
    auto implementation = std::dynamic_pointer_cast<raytracing::RayTracingDeviceImpl>(extension);
    check(static_cast<bool>(implementation), "Metal ray tracing extension type mismatch");
    return raytracing::Device{std::move(implementation)};
}

raytracing::TriangleMesh mesh(Device &device, const raytracing::Device &rt) {
    const std::array vertices{float3{0.f, 0.f, 0.f}, float3{1.f, 0.f, 0.f}, float3{0.f, 1.f, 0.f},
                             float3{2.f, 0.f, 0.f}, float3{3.f, 0.f, 0.f}, float3{2.f, 1.f, 0.f}};
    const std::array indices{0u, 1u, 2u, 3u, 4u, 5u};
    auto v = require(device.create_buffer<float3>(std::span{vertices}, BufferUsage::acceleration_build_input));
    auto i = require(device.create_buffer<std::uint32_t>(std::span{indices}, BufferUsage::acceleration_build_input));
    return require(rt.create_mesh(v, i));
}

// This native shader verifies build output before the DSL ray-query compiler is involved.
constexpr auto query_source = R"msl(
#include <metal_stdlib>
#include <metal_raytracing>
using namespace metal;
using namespace metal::raytracing;
kernel void check_build(instance_acceleration_structure scene [[buffer(0)]],
                        device float4 *values [[buffer(1)]], device uint4 *ids [[buffer(2)]],
                        uint tid [[thread_position_in_grid]]) {
    const float3 origins[] = {float3(.25f, .25f, 3.f), float3(2.25f, .25f, 3.f),
                              float3(5.5f, .75f, 3.f), float3(-2.f, .25f, -.25f),
                              float3(.25f, .25f, -1.f), float3(.25f, .25f, 3.f)};
    const float3 directions[] = {float3(0.f, 0.f, -2.f), float3(0.f, 0.f, -2.f),
                                 float3(0.f, 0.f, -2.f), float3(-2.f, 0.f, 0.f),
                                 float3(0.f, 0.f, 2.f), float3(0.f, 0.f, -2.f)};
    const uint masks[] = {255u, 255u, 255u, 255u, 255u, 0u};
    intersector<triangle_data, instancing> tracer;
    tracer.assume_geometry_type(geometry_type::triangle);
    tracer.force_opacity(forced_opacity::opaque);
    auto hit = tracer.intersect(ray(origins[tid], directions[tid], 0.f, 10.f), scene, masks[tid]);
    bool found = hit.type == intersection_type::triangle;
    values[tid] = found ? float4(hit.distance, hit.triangle_barycentric_coord, 0.f) : float4(10.f, 0.f, 0.f, 0.f);
    ids[tid] = found ? uint4(1u, hit.instance_id, hit.primitive_id, 0u) : uint4(0u, 0xffffffffu, 0xffffffffu, 0u);
}
)msl";

void verify_native_query(Device &device, const raytracing::Accel &accel) {
    auto native = (__bridge id<MTLDevice>)device.implementation()->native_handle();
    auto structure = std::dynamic_pointer_cast<metal::detail::MetalAccelerationStructure>(accel.state());
    check(structure && structure->handle, "missing native Metal TLAS");
    NSError *error = nil;
    auto options = [[MTLCompileOptions alloc] init];
    options.languageVersion = MTLLanguageVersion2_3;
    auto source = [NSString stringWithUTF8String:query_source];
    auto library = [native newLibraryWithSource:source options:options error:&error];
    if (!library)
        throw std::runtime_error{"native query compile failed: " + metal::detail::from_ns(error.localizedDescription)};
    auto function = [library newFunctionWithName:@"check_build"];
    auto pipeline = [native newComputePipelineStateWithFunction:function error:&error];
    if (!pipeline)
        throw std::runtime_error{"native query pipeline failed: " + metal::detail::from_ns(error.localizedDescription)};
    auto values = [native newBufferWithLength:6 * sizeof(float4) options:MTLResourceStorageModeShared];
    auto ids = [native newBufferWithLength:6 * sizeof(uint4) options:MTLResourceStorageModeShared];
    auto queue = [native newCommandQueue];
    auto command_buffer = [queue commandBuffer];
    auto encoder = [command_buffer computeCommandEncoder];
    check(values && ids && queue && command_buffer && encoder, "native query allocation failed");
    [encoder setComputePipelineState:pipeline];
    [encoder setAccelerationStructure:structure->handle atBufferIndex:0];
    for (const auto &child : structure->children) {
        auto mesh = std::dynamic_pointer_cast<metal::detail::MetalAccelerationStructure>(child);
        check(mesh && mesh->handle, "TLAS lost its native BLAS");
        [encoder useResource:mesh->handle usage:MTLResourceUsageRead];
    }
    [encoder setBuffer:values offset:0 atIndex:1];
    [encoder setBuffer:ids offset:0 atIndex:2];
    [encoder dispatchThreads:MTLSizeMake(6, 1, 1) threadsPerThreadgroup:MTLSizeMake(6, 1, 1)];
    [encoder endEncoding];
    [command_buffer commit];
    [command_buffer waitUntilCompleted];
    if (command_buffer.status == MTLCommandBufferStatusError) {
        throw std::runtime_error{"native query execution failed: " +
                                 metal::detail::from_ns(command_buffer.error.localizedDescription)};
    }
    const auto *actual_values = static_cast<const float4 *>(values.contents);
    const auto *actual_ids = static_cast<const uint4 *>(ids.contents);
    const std::array expected_t{1.f, 1.f, 2.f, 1.5f, .5f, 10.f};
    const std::array expected_instance{1u, 1u, 2u, 3u, 0u, 0xffffffffu};
    const std::array expected_primitive{0u, 1u, 0u, 0u, 0u, 0xffffffffu};
    for (std::size_t index = 0; index != expected_t.size(); ++index) {
        const bool found = index != 5;
        check(actual_ids[index][0] == static_cast<std::uint32_t>(found), "native query hit mismatch");
        check(actual_ids[index][1] == expected_instance[index], "native query instance order mismatch");
        check(actual_ids[index][2] == expected_primitive[index], "native query primitive order mismatch");
        near(actual_values[index][0], expected_t[index], "native query parametric t mismatch");
        near(actual_values[index][1], found ? .25f : 0.f, "native query barycentric u mismatch");
        near(actual_values[index][2], found ? .25f : 0.f, "native query barycentric v mismatch");
    }
}

raytracing::Accel build_and_release_inputs(Device &device) {
    auto rt = ray_device(device);
    auto triangle_mesh = mesh(device, rt);
    check(triangle_mesh.state()->kind == rhi::AccelerationStructureState::Kind::triangles,
          "BLAS has wrong structure kind");
    std::weak_ptr<rhi::AccelerationStructureState> weak_mesh = triangle_mesh.state();
    std::array<raytracing::Instance, 4> instances;
    for (std::size_t index = 0; index != instances.size(); ++index) {
        instances[index].mesh = triangle_mesh;
        instances[index].mask = 1u << index;
    }
    instances[1].object_to_world.columns[3][2] = 1.f;
    instances[2].object_to_world.columns[0][0] = 2.f;
    instances[2].object_to_world.columns[1][1] = 3.f;
    instances[2].object_to_world.columns[3] = float4{5.f, 0.f, -1.f, 1.f};
    instances[3].object_to_world = float4x4{{float4{0.f, 0.f, -1.f, 0.f},
        float4{0.f, 1.f, 0.f, 0.f}, float4{1.f, 0.f, 0.f, 0.f}, float4{-5.f, 0.f, 0.f, 1.f}}};
    auto accel = require(rt.create_accel(instances));
    check(accel.state()->children.size() == instances.size(), "TLAS child retention mismatch");
    for (auto &instance : instances) instance.mesh = {};
    triangle_mesh = {};
    check(!weak_mesh.expired(), "TLAS failed to retain a referenced BLAS");
    return accel;
}

template<typename T> void invalid(std::expected<T, Error> value, const char *message) {
    check(!value && value.error().code == ErrorCode::invalid_binding, message);
}

void invalid_resources(Device &device, const raytracing::Accel &accel) {
    auto rt = ray_device(device);
    auto vertices = device.create_buffer<float3>(3u, BufferUsage::acceleration_build_input);
    auto indices = device.create_buffer<std::uint32_t>(3u, BufferUsage::acceleration_build_input);
    invalid(rt.create_mesh(device.create_buffer<float3>(3u), indices), "ordinary vertices accepted");
    invalid(rt.create_mesh(vertices, device.create_buffer<std::uint32_t>(3u)), "ordinary indices accepted");
    invalid(rt.create_mesh({}, indices), "empty vertex handle accepted");
    invalid(rt.create_mesh(vertices, {}), "empty index handle accepted");
    invalid(rt.create_mesh(device.create_buffer<float3>(0u, BufferUsage::acceleration_build_input), indices),
            "zero vertices accepted");
    invalid(rt.create_mesh(vertices, device.create_buffer<std::uint32_t>(0u, BufferUsage::acceleration_build_input)),
            "zero indices accepted");
    invalid(rt.create_mesh(vertices, device.create_buffer<std::uint32_t>(4u, BufferUsage::acceleration_build_input)),
            "incomplete index triple accepted");
    // Oversized metadata must be rejected before native descriptor sizing reads the tiny buffer.
    auto oversized_indices = std::make_shared<metal::detail::MetalBuffer>();
    oversized_indices->owner = device.implementation();
    oversized_indices->device_id = device.id();
    oversized_indices->type = runes::type_of<std::uint32_t>();
    oversized_indices->element_size = sizeof(std::uint32_t);
    oversized_indices->count = (metal::detail::max_triangle_count + 1) * 3;
    oversized_indices->usage = BufferUsage::acceleration_build_input;
    oversized_indices->handle = metal::detail::native_buffer(*indices.state());
    metal::detail::RayTracingDevice native_rt{
        std::dynamic_pointer_cast<metal::detail::MetalDevice>(device.implementation())};
    invalid(native_rt.create_mesh(vertices.state(), oversized_indices),
            "Metal index metadata exceeded its actual buffer before partition sizing");
    // Check the per-part cap without allocating a huge instance list. Native
    // partitioning with lowered caps is covered by runes.curves.metal.partitioned.
    check(metal::detail::valid_instance_count(metal::detail::max_instance_count), "valid instance limit rejected");
    check(!metal::detail::valid_instance_count(metal::detail::max_instance_count + 1),
          "Metal standard instance limit accepted");
    invalid(rt.create_accel({}), "empty TLAS accepted");
    std::array<raytracing::Instance, 1> instance{};
    invalid(rt.create_accel(instance), "empty instance mesh accepted");
    instance[0].mesh = raytracing::TriangleMesh{accel.state()};
    invalid(rt.create_accel(instance), "TLAS accepted as instance mesh");
    instance[0].mesh = raytracing::TriangleMesh{accel.state()->children[0]};
    instance[0].mask = 256u;
    invalid(rt.create_accel(instance), "wide instance mask accepted");
    instance[0].mask = 255u;
    const auto identity = instance[0].object_to_world;
    instance[0].object_to_world.columns[0][0] = 0.f;
    invalid(rt.create_accel(instance), "singular instance transform accepted");
    instance[0].object_to_world = identity;
    instance[0].object_to_world.columns[3][0] = std::numeric_limits<float>::infinity();
    invalid(rt.create_accel(instance), "infinite instance transform accepted");
    instance[0].object_to_world = identity;
    instance[0].object_to_world.columns[1][0] = std::numeric_limits<float>::quiet_NaN();
    invalid(rt.create_accel(instance), "NaN instance transform accepted");
    instance[0].object_to_world = identity;
    instance[0].object_to_world.columns[0][3] = 1.f;
    invalid(rt.create_accel(instance), "non-affine instance transform accepted");
    instance[0].object_to_world = identity;
    auto foreign = require(metal::create_device());
    invalid(rt.create_mesh(foreign.create_buffer<float3>(3u, BufferUsage::acceleration_build_input), indices),
            "foreign vertices accepted");
    invalid(rt.create_mesh(vertices, foreign.create_buffer<std::uint32_t>(3u, BufferUsage::acceleration_build_input)),
            "foreign indices accepted");
    auto foreign_rt = ray_device(foreign);
    instance[0].mesh = mesh(foreign, foreign_rt);
    invalid(rt.create_accel(instance), "foreign BLAS accepted");
    check(!metal::detail::create_metal_raytracing_extension({}), "empty compute device accepted");
}

} // namespace

int main() {
    @autoreleasepool {
        try {
            auto device = metal::create_device();
            if (!device) {
                std::cerr << device.error().describe() << '\n';
                return device.error().code == ErrorCode::backend_unavailable ? 77 : 1;
            }
            auto native = (__bridge id<MTLDevice>)device->implementation()->native_handle();
            if (@available(macOS 11.0, *)) {
                if (!native.supportsRaytracing) return 77;
            } else {
                return 77;
            }
            auto accel = build_and_release_inputs(*device);
            verify_native_query(*device, accel);
            invalid_resources(*device, accel);
            std::cout << "Metal acceleration build tests passed\n";
            return 0;
        } catch (const std::exception &error) {
            std::cerr << error.what() << '\n';
            return 1;
        }
    }
}
