#pragma once

#include "metal_device.hpp"
#include <runes/raytracing/device_interface.hpp>
#include "raytracing/build_limits.hpp"

namespace runes::metal::detail {

std::expected<std::shared_ptr<rhi::DeviceExtension>, Error>
create_metal_raytracing_extension(const std::shared_ptr<rhi::DeviceImpl> &device);

using AS = rhi::AccelerationStructureState;
class BuildCommand;

class RayTracingDevice final : public raytracing::RayTracingDeviceImpl {
    std::shared_ptr<MetalDevice> _device;
    __strong id<MTLDevice> _native;
    raytracing::detail::BuildLimits _limits;

    std::expected<std::shared_ptr<AS>, Error> finish(std::shared_ptr<BuildCommand> command);
    std::expected<std::shared_ptr<MetalBuffer>, Error> allocate_buffer(
        std::size_t size, MTLResourceOptions options) const;
    std::expected<std::shared_ptr<AS>, Error> create_curve_part(std::span<const float4>, std::span<const std::uint32_t>,
                                                                std::span<const float3>,
                                                                const std::shared_ptr<MetalBuffer> &, std::uint32_t);

  public:
    explicit RayTracingDevice(std::shared_ptr<MetalDevice> device, raytracing::detail::BuildLimits limits = {})
        : _device{std::move(device)}, _native{(__bridge id<MTLDevice>)_device->native_handle()}, _limits{limits} {}

    std::expected<std::shared_ptr<AS>, Error> create_mesh(const std::shared_ptr<rhi::BufferState> &vertices,
                                                          const std::shared_ptr<rhi::BufferState> &indices) override;
    std::expected<std::shared_ptr<AS>, Error> create_bspline_curves(
        std::span<const float4>, std::span<const std::uint32_t>, std::span<const float3>) override;
    std::expected<std::shared_ptr<AS>, Error> create_accel(
        std::span<const raytracing::Instance> instances) override;
};

} // namespace runes::metal::detail
