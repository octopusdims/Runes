#pragma once
#include <algorithm>
#include <cstdint>
#include <limits>

namespace runes::raytracing::detail {
// Backend-private caps also let small native tests exercise real partitions.
// They can only lower hardware limits and never discard input geometry.
struct BuildLimits {
    std::uint64_t primitives{std::numeric_limits<std::uint32_t>::max()};
    std::uint64_t instances{std::numeric_limits<std::uint32_t>::max()};
};
inline std::uint32_t build_limit(std::uint64_t hardware, std::uint64_t requested) {
    return static_cast<std::uint32_t>(std::min({hardware, std::max<std::uint64_t>(1, requested),
                                             std::uint64_t{std::numeric_limits<std::uint32_t>::max()}}));
}
} // namespace runes::raytracing::detail
