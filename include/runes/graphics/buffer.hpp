#pragma once

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <source_location>
#include <utility>
#include <vector>

#include <runes/graphics/detail/device_interface.hpp>
#include <runes/texture/texture.hpp>

namespace runes::graphics {

class Device;

template<typename Vertex>
class VertexBuffer {
private:
    std::shared_ptr<detail::VertexBufferState> _state;
    explicit VertexBuffer(std::shared_ptr<detail::VertexBufferState> state)
        : _state{std::move(state)} {}
    friend class Device;
    template<typename, typename, typename>
    friend class RenderPipeline;

public:
    VertexBuffer() = default;
    [[nodiscard]] std::size_t size() const noexcept {
        return _state ? _state->count : 0u;
    }
};

template<typename Index>
concept GraphicsIndex = std::same_as<Index, std::uint16_t> ||
                        std::same_as<Index, std::uint32_t>;

template<GraphicsIndex Index>
class IndexBuffer {
private:
    std::shared_ptr<detail::IndexBufferState> _state;
    explicit IndexBuffer(std::shared_ptr<detail::IndexBufferState> state)
        : _state{std::move(state)} {}
    friend class Device;
    template<typename, typename, typename>
    friend class RenderPipeline;

public:
    IndexBuffer() = default;
    [[nodiscard]] std::size_t size() const noexcept {
        return _state ? _state->count : 0u;
    }
};

class RenderTarget {
private:
    Texture2D<float4> _texture;
    explicit RenderTarget(Texture2D<float4> texture) : _texture{std::move(texture)} {}
    friend class Device;
    friend class RenderEncoder;

public:
    RenderTarget() = default;
    [[nodiscard]] std::uint32_t width(
        const std::source_location &where = std::source_location::current()) const {
        return _texture.width(where);
    }
    [[nodiscard]] std::uint32_t height(
        const std::source_location &where = std::source_location::current()) const {
        return _texture.height(where);
    }
    [[nodiscard]] std::expected<std::vector<float4>, Error> download() const {
        return _texture.download();
    }
    [[nodiscard]] Texture2D<float4> &texture() noexcept { return _texture; }
};

class DepthTarget {
private:
    std::shared_ptr<detail::DepthTargetState> _state;
    explicit DepthTarget(std::shared_ptr<detail::DepthTargetState> state)
        : _state{std::move(state)} {}
    friend class Device;
    friend class RenderEncoder;

public:
    DepthTarget() = default;
    [[nodiscard]] std::uint32_t width() const noexcept {
        return _state ? _state->width : 0u;
    }
    [[nodiscard]] std::uint32_t height() const noexcept {
        return _state ? _state->height : 0u;
    }
};

} // namespace runes::graphics
