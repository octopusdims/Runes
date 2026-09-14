#pragma once

#include <runes/runtime/detail/capture.hpp>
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

#include <runes/texture/detail/capture.hpp>

namespace runes {

template<typename T = float4>
class Texture2D {
private:
    static_assert(std::same_as<T, float4>,
                  "Runes v0.1 textures currently expose float4 pixels");
    std::shared_ptr<detail::TextureState> _state;

    explicit Texture2D(std::shared_ptr<detail::TextureState> state)
        : _state{std::move(state)} {}
    friend class Device;

public:
    using value_type = T;
    Texture2D() = default;

    [[nodiscard]] detail::CapturedTexture<T> operator->() const {
        return detail::CapturedTexture<T>{binding()};
    }
    template<ir::Access Access>
    [[nodiscard]] operator dsl::TextureArg<T, Access>() const {
        return detail::capture_texture<T, Access>(binding(), SourceLocation::current());
    }


    [[nodiscard]] std::uint32_t width(
        const std::source_location &where = std::source_location::current()) const {
        (void)where;
        return _state ? _state->width : 0u;
    }
    [[nodiscard]] std::uint32_t height(
        const std::source_location &where = std::source_location::current()) const {
        (void)where;
        return _state ? _state->height : 0u;
    }

    [[nodiscard]] std::expected<void, Error> upload(
        std::span<const T> pixels,
        const std::source_location &where = std::source_location::current()) {
        detail::reject_host_access_during_recording("texture", where);
        if (!_state || pixels.size() != static_cast<std::size_t>(_state->width) * _state->height) {
            return std::unexpected(Error{.code = ErrorCode::invalid_binding,
                                         .message = "texture upload size does not match extent"});
        }
        return detail::upload_texture(_state, std::as_bytes(pixels));
    }

    [[nodiscard]] std::expected<std::vector<T>, Error> download(
        const std::source_location &where = std::source_location::current()) const {
        detail::reject_host_access_during_recording("texture", where);
        if (!_state) {
            return std::unexpected(Error{.code = ErrorCode::invalid_binding,
                                         .message = "cannot download an empty texture"});
        }
        std::vector<T> result(static_cast<std::size_t>(_state->width) * _state->height);
        auto bytes = detail::download_texture(_state);
        if (!bytes) { return std::unexpected(bytes.error()); }
        if (!bytes->empty()) { std::memcpy(result.data(), bytes->data(), bytes->size()); }
        return result;
    }

    [[nodiscard]] detail::ResourceBinding binding() const noexcept {
        return detail::ResourceBinding{.kind = ir::ParameterKind::texture,
                                       .texture = _state};
    }
};

} // namespace runes
