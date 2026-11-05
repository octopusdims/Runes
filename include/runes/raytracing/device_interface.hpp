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
    create_accel(std::span<const Instance> instances) = 0;
};
} // namespace runes::raytracing
