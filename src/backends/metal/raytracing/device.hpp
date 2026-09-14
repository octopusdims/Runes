#pragma once

#include "../metal_device.hpp"
#include <runes/raytracing/detail/device_interface.hpp>

namespace runes::metal {

std::expected<std::shared_ptr<detail::DeviceExtension>, Error>
create_metal_raytracing_extension(const std::shared_ptr<detail::DeviceImpl> &device);

namespace rt {

using AS = detail::AccelerationStructureState;
class BuildCommand;

class RayTracingDevice final : public raytracing::detail::RayTracingDeviceImpl {
    std::shared_ptr<MetalDevice> _device;
    __strong id<MTLDevice> _native;

    std::expected<std::shared_ptr<AS>, Error> finish(std::shared_ptr<BuildCommand> command);
    std::expected<std::shared_ptr<MetalBuffer>, Error> allocate_buffer(
        std::size_t size, MTLResourceOptions options) const;

  public:
    explicit RayTracingDevice(std::shared_ptr<MetalDevice> device)
        : _device{std::move(device)}, _native{(__bridge id<MTLDevice>)_device->native_handle()} {}

    std::expected<std::shared_ptr<AS>, Error> create_mesh(
        const std::shared_ptr<detail::BufferState> &vertices,
        const std::shared_ptr<detail::BufferState> &indices) override;
    std::expected<std::shared_ptr<AS>, Error> create_accel(
        std::span<const raytracing::Instance> instances) override;
};

} // namespace rt
} // namespace runes::metal
