#pragma once

#include <runes/raytracing/mesh.hpp>
#include <runes/raytracing/accel.hpp>
#include <runes/runtime/rhi/device_extension.hpp>

namespace runes::raytracing {
class RayTracingDeviceImpl : public runes::rhi::DeviceExtension {
  public:
    static constexpr std::string_view extension_name = "runes.raytracing";
    virtual std::expected<std::shared_ptr<runes::rhi::AccelerationStructureState>, Error>
    create_mesh(const std::shared_ptr<runes::rhi::BufferState> &vertices,
                const std::shared_ptr<runes::rhi::BufferState> &indices) = 0;
    virtual std::expected<std::shared_ptr<runes::rhi::AccelerationStructureState>, Error>
    create_host_mesh(std::span<const float3>, std::span<const std::array<std::uint32_t, 3>>) {
        return std::unexpected(Error{.code = ErrorCode::unsupported,
                                     .message = "host triangle build is unavailable on this backend"});
    }
    virtual std::expected<std::shared_ptr<runes::rhi::AccelerationStructureState>, Error>
    create_bspline_curves(std::span<const float4>, std::span<const std::uint32_t>, std::span<const float3>) {
        return std::unexpected(Error{.code = ErrorCode::unsupported,
                                     .message = "native B-spline curves are unavailable on this backend"});
    }
    virtual std::expected<std::shared_ptr<runes::rhi::AccelerationStructureState>, Error>
    create_accel(std::span<const Instance> instances) = 0;
};
} // namespace runes::raytracing
