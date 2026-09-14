#include <runes/runtime/detail/capture.hpp>
#include <runes/raytracing.hpp>

namespace runes::raytracing {
namespace {
Error invalid_device() { return {.code = ErrorCode::invalid_binding, .message = "invalid ray tracing device"}; }
}
std::expected<Device, Error> create_device(const runes::Device &compute) {
    runes::detail::reject_host_access_during_recording("ray tracing device");
    if (!compute.valid()) return std::unexpected(invalid_device());
    auto extension = compute.implementation()->extension(detail::RayTracingDeviceImpl::extension_name);
    if (!extension) return std::unexpected(extension.error());
    auto impl = std::dynamic_pointer_cast<detail::RayTracingDeviceImpl>(*extension);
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
std::expected<Accel, Error> Device::create_accel(std::span<const Instance> instances) const {
    runes::detail::reject_host_access_during_recording("acceleration structure");
    if (!_impl) return std::unexpected(invalid_device());
    auto result = _impl->create_accel(instances);
    if (!result) return std::unexpected(result.error());
    return Accel{std::move(*result)};
}
} // namespace runes::raytracing
