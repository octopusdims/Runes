#pragma once

#include <cstdint>
#include <memory>
#include <utility>

#include <runes/runtime/texture_capture.hpp>

namespace runes {

enum class TextureFilter : std::uint8_t { nearest, linear };
enum class TextureAddressMode : std::uint8_t { clamp_to_edge, repeat };

struct SamplerDesc {
    TextureFilter filter{TextureFilter::nearest};
    TextureAddressMode address_u{TextureAddressMode::clamp_to_edge};
    TextureAddressMode address_v{TextureAddressMode::clamp_to_edge};
    TextureFilter mip_filter{TextureFilter::nearest};
};

class Sampler {
  private:
    std::shared_ptr<rhi::SamplerState> _state;
    explicit Sampler(std::shared_ptr<rhi::SamplerState> state) : _state{std::move(state)} {}
    friend class Device;

  public:
    Sampler() = default;
    [[nodiscard]] operator dsl::SamplerRef() const {
        return detail::capture_sampler(binding(), SourceLocation::current());
    }

    [[nodiscard]] rhi::ResourceBinding binding() const noexcept {
        return rhi::ResourceBinding{.kind = runes::ParameterKind::sampler, .sampler = _state};
    }
};

} // namespace runes
