#pragma once

#include <cstddef>

namespace runes::metal::detail {

// The descriptors use standard limits, without MTLAccelerationStructureUsageExtendedLimits.
inline constexpr std::size_t max_triangle_count = (std::size_t{1} << 28) - 1;
inline constexpr std::size_t max_instance_count = (std::size_t{1} << 24) - 1;

[[nodiscard]] constexpr bool valid_instance_count(std::size_t count) noexcept {
    return count != 0 && count <= max_instance_count;
}

} // namespace runes::metal::detail
