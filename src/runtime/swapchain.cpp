#include <runes/runtime/device.hpp>

namespace runes {
namespace {
Error invalid(std::string message) {
    return Error{.code = ErrorCode::invalid_binding, .message = std::move(message)};
}
bool valid_options(SwapchainOptions options) {
    return options.width > 0 && options.height > 0 && options.buffer_count >= 2;
}
} // namespace

std::expected<std::shared_ptr<rhi::SwapchainImpl>, Error> rhi::DeviceImpl::create_swapchain(NativeSurface,
                                                                                            SwapchainOptions) {
    return std::unexpected(
        Error{.code = ErrorCode::unsupported, .message = "this backend does not support presentation"});
}

std::expected<Swapchain, Error> Device::create_swapchain(NativeSurface surface,
                                                         SwapchainOptions options) const {
    if (!_impl) {
        return std::unexpected(invalid("invalid device"));
    }
    const bool valid_surface = surface.kind == SurfaceKind::xlib_window
        ? surface.display && surface.window_id
        : surface.kind == SurfaceKind::wayland_surface
            ? surface.display && surface.handle
            : surface.kind != SurfaceKind::none && surface.handle;
    if (!valid_surface || !valid_options(options)) {
        return std::unexpected(
            invalid("swapchain requires a valid surface, nonzero extent and at least two buffers"));
    }
    auto state = _impl->create_swapchain(surface, options);
    if (!state) {
        return std::unexpected(state.error());
    }
    if (!*state || (*state)->device_id != id() || (*state)->owner != _impl) {
        return std::unexpected(invalid("backend returned an invalid swapchain"));
    }
    return Swapchain{std::move(*state)};
}

std::expected<void, Error> Swapchain::resize(std::uint32_t width, std::uint32_t height) const {
    if (!_state || !width || !height) {
        return std::unexpected(invalid("invalid swapchain or zero extent"));
    }
    auto options = _state->options;
    options.width = width;
    options.height = height;
    return _state->configure(options);
}

std::expected<void, Error> Swapchain::set_vsync(bool enabled) const {
    if (!_state) {
        return std::unexpected(invalid("invalid swapchain"));
    }
    auto options = _state->options;
    options.vsync = enabled;
    return _state->configure(options);
}

std::expected<bool, Error> CommandEncoder::present(const Swapchain &swapchain,
                                                   const Texture2D<float4> &image) {
    const auto texture = image.binding().texture;
    if (_finished || !swapchain._state || !texture || !texture->width || !texture->height ||
        texture->device_id != swapchain.device_id() || texture->format != rhi::TextureFormat::rgba32float) {
        return std::unexpected(invalid(
            "present requires an open encoder, swapchain and nonempty RGBA32F image from the same device"));
    }
    auto command = swapchain._state->prepare_present(texture);
    if (!command) {
        return std::unexpected(command.error());
    }
    if (!*command) {
        return false;
    }
    record(std::move(*command));
    return true;
}

} // namespace runes
