#pragma once
#include <algorithm>
#include <compare>
#include <cstddef>
#include <string_view>

namespace runes {
template<std::size_t N>
struct FixedString {
    char value[N]{};

    consteval FixedString(const char (&text)[N]) { std::copy_n(text, N, value); }
    [[nodiscard]] constexpr std::string_view view() const noexcept {
        return {value, N - 1u};
    }
    [[nodiscard]] constexpr auto operator<=>(const FixedString &) const = default;
};

} // namespace runes
