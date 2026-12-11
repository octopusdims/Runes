#pragma once

#include "vulkan_device.hpp"
#include <runes/raytracing/device_interface.hpp>
namespace runes::vulkan::detail {

using AS = rhi::AccelerationStructureState;
class BuildCommand;

class RayTracingDevice final : public raytracing::RayTracingDeviceImpl {
    std::shared_ptr<VulkanDevice> _device;

    std::expected<std::shared_ptr<AS>, Error> finish(std::shared_ptr<BuildCommand> command);

public:
    explicit RayTracingDevice(std::shared_ptr<VulkanDevice> device) : _device{std::move(device)} {}

    std::expected<std::shared_ptr<AS>, Error> create_mesh(const std::shared_ptr<rhi::BufferState> &vertices,
                                                          const std::shared_ptr<rhi::BufferState> &indices) override;
    std::expected<std::shared_ptr<AS>, Error> create_bspline_curves(
        std::span<const float4>, std::span<const std::uint32_t>, std::span<const float3>) override;

    std::expected<std::shared_ptr<AS>, Error> create_accel(std::span<const raytracing::Instance> instances) override;
};
} // namespace runes::vulkan::detail
