#pragma once

#include "compiler.hpp"
#include <runes/raytracing/detail/device_interface.hpp>

namespace runes::cpu::internal {
// The dispatch validates the concrete CPU acceleration once, before JIT entry.
[[nodiscard]] void *acceleration_binding(detail::AccelerationStructureState &);
[[nodiscard]] std::shared_ptr<detail::DeviceExtension> create_raytracing_extension(std::shared_ptr<detail::DeviceImpl>);

// Pointer-only helper ABI. Result words: hit, t, instance, primitive, u, v.
void trace_ray(Invocation *, unsigned binding, const float *ray, std::uint32_t mask, std::uint32_t any_hit,
               std::uint32_t *result) noexcept;
// Scalar oracle for portable traversal and packet-intersection validation.
void trace_ray_reference(Invocation *, unsigned binding, const float *ray, std::uint32_t mask, std::uint32_t any_hit,
                         std::uint32_t *result) noexcept;
} // namespace runes::cpu::internal
