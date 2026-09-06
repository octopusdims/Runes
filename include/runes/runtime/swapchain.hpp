#pragma once

#include <runes/runtime/rhi/swapchain_interface.hpp>

namespace runes {

class Swapchain {
    std::shared_ptr<detail::SwapchainImpl> _state;
    explicit Swapchain(std::shared_ptr<detail::SwapchainImpl> state) : _state{std::move(state)} {}
    friend class Device;
    friend class CommandEncoder;

  public:
    Swapchain() = default;
    [[nodiscard]] bool valid() const noexcept { return static_cast<bool>(_state); }
    [[nodiscard]] DeviceId device_id() const noexcept { return _state ? _state->device_id : 0; }
    [[nodiscard]] SwapchainOptions options() const noexcept {
        return _state ? _state->options : SwapchainOptions{};
    }
    // Window operations and present recording must be serialized on the window's UI thread.
    [[nodiscard]] std::expected<void, Error> resize(std::uint32_t width, std::uint32_t height) const;
    [[nodiscard]] std::expected<void, Error> set_vsync(bool enabled) const;
};

} // namespace runes
