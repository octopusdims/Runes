#include <runes/raytracing.hpp>
#include <runes/dsl.hpp>
#include <runes/codegen/msl.hpp>
#include "../common/recording.hpp"
#include "backends/metal/metal_ray_device.hpp"
#include "backends/metal/metal_ray_resource.hpp"
#include <stdexcept>

namespace runes::tests {
void verify_legacy_metal_ray_shader(Device &device) {
    Kernel1D kernel = [](AccelRef scene, BufferWrite<float> out) {
        const Ray ray{float3{0, 0, 1}, float3{0, 0, -1}, 0.f, 10.f};
        out.write(0u, scene.trace_closest(ray).t);
        out.write(1u, cast<float>(scene.occluded(ray)));
    };
    const auto artifact = codegen::compile_msl(executable(kernel));
    if (!artifact)
        throw std::runtime_error{artifact.error().describe()};
    auto native = (__bridge id<MTLDevice>)device.implementation()->native_handle();
    auto source = [[NSString alloc] initWithBytes:artifact->source.data()
                                           length:artifact->source.size()
                                         encoding:NSUTF8StringEncoding];
    for (bool grouped : {false, true}) {
        auto options = [[MTLCompileOptions alloc] init];
        options.languageVersion = MTLLanguageVersion2_4;
        if (grouped)
            options.preprocessorMacros = @{@"RUNES_GROUPED_RAY_QUERIES" : @1};
        NSError *error = nil;
        auto library = [native newLibraryWithSource:source options:options error:&error];
        if (!library)
            throw std::runtime_error{"legacy MSL 2.4 ray source failed: " +
                                     metal::detail::from_ns(error.localizedDescription)};
    }
}
raytracing::Device partitioned_metal_device(Device &device) {
    return raytracing::Device{std::make_shared<metal::detail::RayTracingDevice>(
        std::dynamic_pointer_cast<metal::detail::MetalDevice>(device.implementation()),
        raytracing::detail::BuildLimits{1, 2})};
}
void check_metal_partitions(const raytracing::Geometry &curve, const raytracing::Accel &scene) {
    const auto geometry = std::static_pointer_cast<metal::detail::MetalAccelerationStructure>(curve.state());
    const auto accel = std::static_pointer_cast<metal::detail::MetalAccelerationStructure>(scene.state());
    if (geometry->children.size() != 4 || accel->groups.size() != 6)
        throw std::runtime_error{"lowered Metal limits did not create four curve parts and six scene parts"};
}
} // namespace runes::tests
