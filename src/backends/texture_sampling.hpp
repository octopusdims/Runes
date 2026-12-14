#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace runes::detail {
// Shared scalar reference for the Interpreter and LLVM's scalar and packet helpers.
// RGBA32F levels are tightly packed in decreasing order of extent.
inline void sample_rgba_level(const std::byte *pixels, std::uint32_t width, std::uint32_t height,
                              float input_u, float input_v, bool repeat_u, bool repeat_v, bool linear,
                              float *result) noexcept {
    auto address = [](float x, bool repeat) { return repeat ? x - std::floor(x) : std::clamp(x, 0.0f, 1.0f); };
    auto index = [](std::int64_t i, std::uint64_t extent, bool repeat) {
        const auto n = static_cast<std::int64_t>(extent);
        return repeat ? (i % n + n) % n : std::clamp(i, std::int64_t{0}, n - 1);
    };
    auto load = [&](std::int64_t x, std::int64_t y) {
        const auto offset = (index(y, height, repeat_v) * width + index(x, width, repeat_u)) * 4;
        std::array<float, 4> value;
        std::memcpy(value.data(), pixels + offset * sizeof(float), 4 * sizeof(float));
        return value;
    };
    const double u = address(input_u, repeat_u), v = address(input_v, repeat_v);
    if (!linear) {
        const auto value = load(static_cast<std::int64_t>(u * width), static_cast<std::int64_t>(v * height));
        std::copy(value.begin(), value.end(), result);
    } else {
        const auto fx = u * width - 0.5, fy = v * height - 0.5;
        const auto x = static_cast<std::int64_t>(std::floor(fx)), y = static_cast<std::int64_t>(std::floor(fy));
        const auto tx = static_cast<float>(fx - x), ty = static_cast<float>(fy - y);
        const auto tl = load(x, y), tr = load(x + 1, y), bl = load(x, y + 1), br = load(x + 1, y + 1);
        for (unsigned c = 0; c < 4; ++c)
            result[c] = std::lerp(std::lerp(tl[c], tr[c], tx), std::lerp(bl[c], br[c], tx), ty);
    }
}
inline void sample_rgba(const std::byte *pixels, std::uint32_t width, std::uint32_t height,
                        std::uint32_t levels, float u, float v, float lod, bool repeat_u, bool repeat_v,
                        bool linear, bool mip_linear, float *result) noexcept {
    if (levels == 1u)
        return sample_rgba_level(pixels, width, height, u, v, repeat_u, repeat_v, linear, result);
    lod = std::clamp(lod, 0.f, float(levels - 1));
    // The nearest-level convention chooses the smaller level at exactly n + 0.5.
    const auto level = mip_linear ? std::uint32_t(lod) : std::uint32_t(std::ceil(lod - .5f));
    auto advance = [&] {
        pixels += std::size_t(width) * height * 4 * sizeof(float);
        width = std::max(1u, width / 2);
        height = std::max(1u, height / 2);
    };
    for (std::uint32_t i = 0; i < level; ++i) advance();
    sample_rgba_level(pixels, width, height, u, v, repeat_u, repeat_v, linear, result);
    if (mip_linear && lod > float(level) && level + 1 < levels) {
        advance();
        float next[4];
        sample_rgba_level(pixels, width, height, u, v, repeat_u, repeat_v, linear, next);
        for (int i = 0; i < 4; ++i) result[i] = std::lerp(result[i], next[i], lod - float(level));
    }
}
} // namespace runes::detail
