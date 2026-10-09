#pragma once
#include <runes/gui/window.hpp>
#include <expected>
#include <span>
#include <vector>

namespace runes::window_detail {
void resize_rgba8(std::span<const std::uint8_t>, WindowSize source, std::size_t stride, WindowSize destination,
                  std::vector<std::uint8_t> &output);
class SoftwareSurface {
    struct Impl;
    std::unique_ptr<Impl> _impl;

  public:
    explicit SoftwareSurface(NativeSurface);
    ~SoftwareSurface();
    std::expected<bool, Error> present(std::span<const std::uint8_t>, WindowSize);
};
} // namespace runes::window_detail
