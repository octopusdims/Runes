#pragma once

#include "../vulkan_common.hpp"
#include <runes/raytracing/detail/device_interface.hpp>
namespace runes::vulkan::rt {

using AS = detail::AccelerationStructureState;
class BuildCommand;

class RayTracingDevice final : public raytracing::detail::RayTracingDeviceImpl {
    std::shared_ptr<VulkanDevice> _device;

    std::expected<std::shared_ptr<AS>, Error> finish(std::shared_ptr<BuildCommand> command);

public:
    explicit RayTracingDevice(std::shared_ptr<VulkanDevice> device) : _device{std::move(device)} {}

    std::expected<std::shared_ptr<AS>, Error> create_mesh(
        const std::shared_ptr<detail::BufferState> &vertices,
        const std::shared_ptr<detail::BufferState> &indices) override;

    std::expected<std::shared_ptr<AS>, Error> create_accel(std::span<const raytracing::Instance> instances) override;
};
} // namespace runes::vulkan::rt
