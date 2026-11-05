#pragma once

#include <runes/raytracing/trace.hpp>
#include <runes/runtime/capture.hpp>

namespace runes::raytracing::detail {

// Registration happens at each operation, so read-only captures do not acquire
// write permissions merely because the runtime handle also supports writes.
[[nodiscard]] inline dsl::AccelRef capture_accel(const rhi::ResourceBinding &binding, SourceLocation location = {}) {
    const auto parameter = runes::detail::capture_parameter(binding, runes::ParameterKind::acceleration_structure, {},
                                                            runes::ResourceAccess::read, std::move(location));
    return {dsl::detail::Recorder::current(), parameter, std::in_place};
}

class CapturedAccel {
    rhi::ResourceBinding _binding;

  public:
    explicit CapturedAccel(rhi::ResourceBinding binding) : _binding{std::move(binding)} {}
    [[nodiscard]] const CapturedAccel *operator->() const noexcept { return this; }
    template <dsl::detail::ResourceIndexArgument M = std::uint32_t>
    [[nodiscard]] dsl::Hit trace_closest(const dsl::Ray &ray, M &&mask = 0xffu,
                                         const std::source_location &where = std::source_location::current()) const {
        return capture_accel(_binding, SourceLocation::current(where)).trace_closest(ray, std::forward<M>(mask), where);
    }
    template <dsl::detail::ResourceIndexArgument M = std::uint32_t>
    [[nodiscard]] dsl::Bool occluded(const dsl::Ray &ray, M &&mask = 0xffu,
                                     const std::source_location &where = std::source_location::current()) const {
        return capture_accel(_binding, SourceLocation::current(where)).occluded(ray, std::forward<M>(mask), where);
    }
};

} // namespace runes::raytracing::detail
