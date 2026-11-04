#pragma once
#include <cstdint>
#include <compare>

namespace runes {
struct DispatchSize {
    std::uint32_t x{1};
    std::uint32_t y{1};
    std::uint32_t z{1};

    [[nodiscard]] static constexpr DispatchSize one(std::uint32_t x) noexcept { return {x, 1u, 1u}; }
    [[nodiscard]] static constexpr DispatchSize two(std::uint32_t x, std::uint32_t y) noexcept { return {x, y, 1u}; }
    [[nodiscard]] static constexpr DispatchSize three(std::uint32_t x, std::uint32_t y, std::uint32_t z) noexcept {
        return {x, y, z};
    }
    [[nodiscard]] constexpr std::uint64_t volume() const noexcept { return static_cast<std::uint64_t>(x) * y * z; }
    [[nodiscard]] constexpr auto operator<=>(const DispatchSize &) const = default;
};

using ThreadgroupSize = DispatchSize;

} // namespace runes
