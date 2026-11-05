#include "swapchain.hpp"
#include "resource.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>

namespace runes::cpu::internal {
namespace {
std::unexpected<Error> invalid(std::string message) {
    return std::unexpected(Error{.code = ErrorCode::invalid_binding, .message = std::move(message)});
}
class Present final : public detail::ExtensionCommand {
    std::shared_ptr<detail::SwapchainImpl> _chain;
    std::shared_ptr<Texture> _image;
    std::shared_ptr<detail::PresentationTarget> _target;
    std::shared_ptr<detail::PresentationFrame> _frame;

  public:
    Present(std::shared_ptr<detail::SwapchainImpl> chain, std::shared_ptr<Texture> image,
            std::shared_ptr<detail::PresentationTarget> target, std::shared_ptr<detail::PresentationFrame> frame)
        : _chain(std::move(chain)), _image(std::move(image)), _target(std::move(target)), _frame(std::move(frame)) {}
    std::vector<detail::ResourceUsage> resource_usages() const override {
        return {{_image, runes::ResourceAccess::read, detail::PipelineStage::transfer},
                {_chain, runes::ResourceAccess::write, detail::PipelineStage::transfer}};
    }
    std::expected<void, Error> validate(DeviceId device) const override {
        if (_chain->device_id != device || _image->device_id != device)
            return invalid("foreign CPU presentation resource");
        return {};
    }
    std::expected<void, Error> encode(const detail::NativeCommandContext &context) const override {
        if (context.backend != detail::BackendKind::cpu || context.device_id != _chain->device_id)
            return invalid("CPU presentation requires its owning CPU stream");
        if (_target->closed()) return {};
        const auto count = std::size_t(_image->width) * _image->height;
        if (_frame->extent != detail::FrameExtent{_image->width, _image->height} || _frame->pixels.size() != count * 4)
            return invalid("presentation target returned an invalid frame reservation");
        {
            std::scoped_lock lock{_image->mutex};
            for (std::size_t i = 0; i < count; ++i) {
                float pixel[4];
                std::memcpy(pixel, _image->bytes.data() + i * sizeof(pixel), sizeof(pixel));
                for (unsigned c = 0; c < 3; ++c) {
                    const auto value = std::isnan(pixel[c]) ? 0.0f : std::clamp(pixel[c], 0.0f, 1.0f);
                    _frame->pixels[i * 4 + c] = static_cast<std::uint8_t>(std::floor(value * 255.0f + 0.5f));
                }
                _frame->pixels[i * 4 + 3] = 255;
            }
        }
        return _target->enqueue(_frame);
    }
};

class Swapchain final : public detail::SwapchainImpl, public std::enable_shared_from_this<Swapchain> {
    std::shared_ptr<detail::PresentationTarget> _target;

  public:
    explicit Swapchain(std::shared_ptr<detail::PresentationTarget> target) : _target(std::move(target)) {}
    std::expected<void, Error> configure(SwapchainOptions next) override {
        auto result = _target->configure(next);
        if (!result) return result;
        options = next;
        return {};
    }
    std::expected<std::shared_ptr<detail::ExtensionCommand>, Error>
    prepare_present(std::shared_ptr<detail::TextureState> image) override {
        auto texture = std::dynamic_pointer_cast<Texture>(image);
        if (!texture || texture->device_id != device_id) return invalid("presentation requires an owned CPU texture");
        auto frame = _target->reserve({image->width, image->height});
        if (!frame) return std::unexpected(frame.error());
        if (!*frame) return std::shared_ptr<detail::ExtensionCommand>{};
        return std::make_shared<Present>(shared_from_this(), std::move(texture), _target, std::move(*frame));
    }
};
} // namespace

std::expected<std::shared_ptr<detail::SwapchainImpl>, Error>
make_swapchain(const std::shared_ptr<detail::DeviceImpl> &owner, NativeSurface surface, SwapchainOptions options) {
    if (!surface.presentation ||
        (surface.kind != SurfaceKind::win32_window && surface.kind != SurfaceKind::xlib_window &&
         surface.kind != SurfaceKind::wayland_surface))
        return std::unexpected(
            Error{.code = ErrorCode::unsupported, .message = "CPU swapchain requires a GUI presentation target"});
    auto chain = std::make_shared<Swapchain>(std::move(surface.presentation));
    chain->owner = owner;
    chain->device_id = owner->device_id();
    const auto configured = chain->configure(options);
    if (!configured) return std::unexpected(configured.error());
    return chain;
}

} // namespace runes::cpu::internal
