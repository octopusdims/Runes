#pragma once

#include <runes/raytracing/detail/device_interface.hpp>
#include <runes/runtime/device.hpp>

namespace runes::raytracing {
class Device {
    std::shared_ptr<detail::RayTracingDeviceImpl> _impl;
public:
    Device() = default;
    explicit Device(std::shared_ptr<detail::RayTracingDeviceImpl> impl) : _impl{std::move(impl)} {}
    [[nodiscard]] bool valid() const noexcept { return static_cast<bool>(_impl); }
    // Synchronous: the returned immutable structure is ready on the host. Prior GPU
    // writes on other streams must complete before calling these factories.
    // Vertices must be finite; flat indices must be in range. Contents are not read back.
    [[nodiscard]] std::expected<TriangleMesh, Error> create_mesh(
        const Buffer<float3> &vertices, const Buffer<std::uint32_t> &indices) const;
    // Instance indices in Hit are the input order, independent of instance masks.
    [[nodiscard]] std::expected<Accel, Error> create_accel(std::span<const Instance> instances) const;
};
[[nodiscard]] std::expected<Device, Error> create_device(const runes::Device &compute);
} // namespace runes::raytracing
