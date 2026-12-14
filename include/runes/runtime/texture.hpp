#pragma once

#include <runes/runtime/capture.hpp>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <expected>
#include <memory>
#include <mutex>
#include <source_location>
#include <span>
#include <utility>
#include <vector>

#include <runes/runtime/texture_capture.hpp>

namespace runes {

template <typename T = float4> class Texture2D {
  private:
    static_assert(std::same_as<T, float4>, "Runes v0.1 textures currently expose float4 pixels");
    std::shared_ptr<rhi::TextureState> _state;

    explicit Texture2D(std::shared_ptr<rhi::TextureState> state) : _state{std::move(state)} {}
    friend class Device;

  public:
    using value_type = T;
    Texture2D() = default;

    [[nodiscard]] detail::CapturedTexture<T> operator->() const { return detail::CapturedTexture<T>{binding()}; }
    template <runes::ResourceAccess Access> [[nodiscard]] operator dsl::TextureArg<T, Access>() const {
        return detail::capture_texture<T, Access>(binding(), SourceLocation::current());
    }

    [[nodiscard]] std::uint32_t width(const std::source_location &where = std::source_location::current()) const {
        (void)where;
        return _state ? _state->width : 0u;
    }
    [[nodiscard]] std::uint32_t height(const std::source_location &where = std::source_location::current()) const {
        (void)where;
        return _state ? _state->height : 0u;
    }

    [[nodiscard]] std::uint32_t mip_count() const noexcept { return _state ? _state->mip_count : 0; }
    [[nodiscard]] std::uint32_t width(std::uint32_t level) const noexcept {
        return level < mip_count() ? _state->level_width(level) : 0;
    }
    [[nodiscard]] std::uint32_t height(std::uint32_t level) const noexcept {
        return level < mip_count() ? _state->level_height(level) : 0;
    }
    [[nodiscard]] std::expected<void, Error>
    upload(std::span<const T> pixels, const std::source_location &where = std::source_location::current()) {
        return upload_level(0, pixels, where);
    }
    [[nodiscard]] std::expected<void, Error>
    upload_level(std::uint32_t level, std::span<const T> pixels, const std::source_location &where = std::source_location::current()) {
        detail::reject_host_access_during_recording("texture", where);
        if (level >= mip_count() || pixels.size_bytes() != _state->size_bytes(level)) {
            return std::unexpected(
                Error{.code = ErrorCode::invalid_binding, .message = "texture upload size does not match extent"});
        }
        return rhi::upload_texture(_state, std::as_bytes(pixels), level);
    }

    [[nodiscard]] std::expected<std::vector<T>, Error>
    download(const std::source_location &where = std::source_location::current()) const {
        return download_level(0, where);
    }
    [[nodiscard]] std::expected<std::vector<T>, Error>
    download_level(std::uint32_t level, const std::source_location &where = std::source_location::current()) const {
        detail::reject_host_access_during_recording("texture", where);
        if (level >= mip_count()) {
            return std::unexpected(
                Error{.code = ErrorCode::invalid_binding, .message = "cannot download missing texture level"});
        }
        std::vector<T> result(_state->size_bytes(level) / sizeof(T));
        auto bytes = rhi::download_texture(_state, level);
        if (!bytes) {
            return std::unexpected(bytes.error());
        }
        if (!bytes->empty()) {
            std::memcpy(result.data(), bytes->data(), bytes->size());
        }
        return result;
    }

    [[nodiscard]] rhi::ResourceBinding binding() const noexcept {
        return rhi::ResourceBinding{.kind = runes::ParameterKind::texture, .texture = _state};
    }
};

// Build an area-filtered RGBA32F pyramid. Fractional source texels on odd
// dimensions contribute to both adjacent footprints instead of being dropped.
[[nodiscard]] inline std::vector<std::vector<float4>>
generate_mip_chain(std::uint32_t width, std::uint32_t height, std::span<const float4> base) {
    if (!width || !height || std::size_t(width) * height != base.size())
        throw std::invalid_argument{"invalid mip base extent"};
    std::vector<std::vector<float4>> chain;
    chain.emplace_back(base.begin(), base.end());
    while (width > 1 || height > 1) {
        const auto w = std::max(1u, width / 2), h = std::max(1u, height / 2);
        const auto &source = chain.back();
        std::vector<float4> output(std::size_t(w) * h);
        for (std::uint32_t y = 0; y < h; ++y) {
            const double y0 = double(y) * height / h, y1 = double(y + 1) * height / h;
            for (std::uint32_t x = 0; x < w; ++x) {
                const double x0 = double(x) * width / w, x1 = double(x + 1) * width / w;
                double sum[4]{};
                for (auto j = std::uint32_t(y0); j < y1; ++j)
                    for (auto i = std::uint32_t(x0); i < x1; ++i) {
                        const double weight = (std::min(x1, i + 1.) - std::max(x0, double(i))) *
                                              (std::min(y1, j + 1.) - std::max(y0, double(j)));
                        const auto &pixel = source[std::size_t(j) * width + i];
                        for (unsigned c = 0; c < 4; ++c) sum[c] += weight * pixel[c];
                    }
                auto &dst = output[std::size_t(y) * w + x];
                for (unsigned c = 0; c < 4; ++c) dst[c] = float(sum[c] / ((x1 - x0) * (y1 - y0)));
            }
        }
        chain.push_back(std::move(output));
        width = w;
        height = h;
    }
    return chain;
}
} // namespace runes
