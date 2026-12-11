#include <runes/runtime/capture.hpp>
#include <runes/raytracing.hpp>
#include "curve_data.hpp"

namespace runes::raytracing {
namespace {
Error invalid_device() { return {.code = ErrorCode::invalid_binding, .message = "invalid ray tracing device"}; }
}
std::expected<Device, Error> create_device(const runes::Device &compute) {
    runes::detail::reject_host_access_during_recording("ray tracing device");
    if (!compute.valid()) return std::unexpected(invalid_device());
    auto extension = compute.implementation()->extension(RayTracingDeviceImpl::extension_name);
    if (!extension) return std::unexpected(extension.error());
    auto impl = std::dynamic_pointer_cast<RayTracingDeviceImpl>(*extension);
    if (!impl) return std::unexpected(Error{.code = ErrorCode::unsupported,
                                          .message = "ray tracing extension has incompatible type"});
    return Device{std::move(impl)};
}
std::expected<TriangleMesh, Error> Device::create_mesh(
    const Buffer<float3> &vertices, const Buffer<std::uint32_t> &indices) const {
    runes::detail::reject_host_access_during_recording("triangle mesh");
    if (!_impl) return std::unexpected(invalid_device());
    auto result = _impl->create_mesh(vertices.state(), indices.state());
    if (!result) return std::unexpected(result.error());
    return TriangleMesh{std::move(*result)};
}
std::expected<TriangleMesh, Error> Device::create_host_mesh(
    std::span<const float3> vertices, std::span<const std::array<std::uint32_t, 3>> indices) const {
    runes::detail::reject_host_access_during_recording("host triangle mesh");
    if (!_impl) return std::unexpected(invalid_device());
    auto result = _impl->create_host_mesh(vertices, indices);
    if (!result) return std::unexpected(result.error());
    return TriangleMesh{std::move(*result)};
}
std::expected<Geometry, Error> Device::create_bspline_curves(
    std::span<const float4> controls, std::span<const std::uint32_t> first_controls,
    std::span<const float3> normals) const {
    runes::detail::reject_host_access_during_recording("B-spline curves");
    if (!_impl) return std::unexpected(invalid_device());
    if (auto valid = detail::validate_curves(controls, first_controls, normals); !valid)
        return std::unexpected(valid.error());
    auto result = _impl->create_bspline_curves(controls, first_controls, normals);
    if (!result) return std::unexpected(result.error());
    return Geometry{std::move(*result)};
}
std::expected<Accel, Error> Device::create_accel(std::span<const Instance> instances) const {
    runes::detail::reject_host_access_during_recording("acceleration structure");
    if (!_impl) return std::unexpected(invalid_device());
    auto result = _impl->create_accel(instances);
    if (!result) return std::unexpected(result.error());
    return Accel{std::move(*result)};
}
} // namespace runes::raytracing
