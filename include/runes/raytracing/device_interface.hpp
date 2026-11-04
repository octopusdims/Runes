#pragma once

#include <runes/raytracing/mesh.hpp>
#include <runes/raytracing/accel.hpp>
#include <runes/runtime/rhi/device_extension.hpp>

namespace runes::raytracing::detail {
class RayTracingDeviceImpl : public runes::detail::DeviceExtension {
  public:
    static constexpr std::string_view extension_name = "runes.raytracing";
    virtual std::expected<std::shared_ptr<runes::detail::AccelerationStructureState>, Error>
    create_mesh(const std::shared_ptr<runes::detail::BufferState> &vertices,
                const std::shared_ptr<runes::detail::BufferState> &indices) = 0;
    virtual std::expected<std::shared_ptr<runes::detail::AccelerationStructureState>, Error>
    create_accel(std::span<const Instance> instances) = 0;
};
} // namespace runes::raytracing::detail
