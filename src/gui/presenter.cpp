#include "presenter.hpp"
#include <algorithm>
#include <limits>
#include <optional>
#include <stdexcept>

namespace runes::window_detail {
namespace {
std::unexpected<Error> invalid(std::string message) {
    return std::unexpected(Error{.code = ErrorCode::invalid_binding, .message = std::move(message)});
}
std::optional<std::size_t> frame_bytes(detail::FrameExtent extent) {
    const auto pixels = std::uint64_t(extent.width) * extent.height;
    if (!extent.width || !extent.height || pixels > std::numeric_limits<std::size_t>::max() / 4) return {};
    return static_cast<std::size_t>(pixels) * 4;
}
} // namespace
Presenter::Presenter(NativeSurface surface, std::function<WindowSize()> drawable,
                     std::unique_ptr<NativePresenter> native)
    : _surface(std::move(surface)), _drawable(std::move(drawable)), _native(std::move(native)) {
    _surface.presentation.reset();
}
Presenter::~Presenter() {
    // Window closes native state on its UI thread before releasing its reference.
    // Pending commands may release the remaining, data-only object on a worker.
    if (_native && !on_window_thread()) std::terminate();
    if (on_window_thread()) close();
}
bool Presenter::on_window_thread() const noexcept { return std::this_thread::get_id() == _owner; }
std::expected<void, Error> Presenter::configure(SwapchainOptions options) {
    if (!on_window_thread()) return invalid("presentation configuration requires the window thread");
    if (closed()) return invalid("presentation target is closed");
    const auto bytes = frame_bytes({options.width, options.height});
    if (!bytes || options.buffer_count < 2) return invalid("invalid presentation extent or buffer count");
    if (_capacity) {
        if (_capacity != options.buffer_count)
            return invalid("presentation target already uses a different buffer count");
        invalidate();
        return {};
    }
    try {
        if (!_native) {
#ifdef _WIN32
            if (_surface.kind == SurfaceKind::win32_window) _native = make_win32_presenter(_surface);
#elif !defined(__APPLE__)
            if (_surface.kind == SurfaceKind::xlib_window) _native = make_x11_presenter(_surface);
            if (_surface.kind == SurfaceKind::wayland_surface)
                _native = make_wayland_presenter(_surface, options.buffer_count);
#endif
        }
        if (!_native)
            return std::unexpected(Error{.code = ErrorCode::unsupported,
                                         .message = "software presentation requires Win32, X11 or Wayland"});
        auto black = std::make_shared<detail::PresentationFrame>();
        black->extent = {options.width, options.height};
        black->pixels.resize(*bytes);
        for (std::size_t i = 3; i < *bytes; i += 4) black->pixels[i] = 255;
        std::scoped_lock lock{_mutex};
        _reservations.push_back({black, true});
        _last_frame = std::move(black);
        _capacity = options.buffer_count;
        _dirty = true; // poll_events paints the initial frame, mapping Wayland.
        return {};
    } catch (const std::exception &error) {
        return std::unexpected(Error{.code = ErrorCode::execution_failed, .message = error.what()});
    }
}
std::expected<std::shared_ptr<detail::PresentationFrame>, Error> Presenter::reserve(detail::FrameExtent extent) {
    if (!on_window_thread()) return invalid("frame reservation requires the window thread");
    if (closed()) return std::shared_ptr<detail::PresentationFrame>{};
    if (!_capacity) return invalid("presentation target is not configured");
    const auto bytes = frame_bytes(extent);
    if (!bytes) return invalid("invalid software frame extent");
    const auto drawable = _drawable();
    if (!drawable.width || !drawable.height || !_native->available())
        return std::shared_ptr<detail::PresentationFrame>{};
    try {
        std::scoped_lock lock{_mutex};
        std::erase_if(_reservations, [](const auto &reservation) { return reservation.frame.expired(); });
        if (_reservations.size() >= _capacity) return std::shared_ptr<detail::PresentationFrame>{};
        auto frame = std::make_shared<detail::PresentationFrame>();
        frame->extent = extent;
        frame->pixels.resize(*bytes);
        _reservations.push_back({frame, false});
        return frame;
    } catch (const std::exception &error) {
        return std::unexpected(Error{.code = ErrorCode::execution_failed, .message = error.what()});
    }
}
std::expected<void, Error> Presenter::enqueue(std::shared_ptr<const detail::PresentationFrame> frame) {
    if (closed()) return {};
    if (!frame) return invalid("missing presentation frame");
    const auto bytes = frame_bytes(frame->extent);
    if (!bytes || frame->pixels.size() != *bytes) return invalid("software frame storage does not cover its extent");
    std::scoped_lock lock{_mutex};
    if (closed()) return {};
    const auto slot = std::find_if(_reservations.begin(), _reservations.end(),
                                   [&](const auto &reservation) { return reservation.frame.lock() == frame; });
    if (slot == _reservations.end() || slot->handed_off)
        return invalid("frame is not an unused reservation of this target");
    _pending.push_back(std::move(frame));
    slot->handed_off = true;
    return {};
}
std::expected<bool, Error> Presenter::paint(const detail::PresentationFrame &frame, WindowSize size) {
    resize_rgba8(frame.pixels, {frame.extent.width, frame.extent.height}, std::size_t(frame.extent.width) * 4, size,
                 _scaled);
    return _native->present(_scaled, size);
}
std::expected<void, Error> Presenter::poll() {
    if (!on_window_thread()) return invalid("native painting requires the window thread");
    if (closed() || !_capacity) return {};
    try {
        const auto size = _drawable();
        if (!size.width || !size.height) {
            std::scoped_lock lock{_mutex};
            _pending.clear();
            _dirty = true;
            return {};
        }
        for (;;) {
            std::shared_ptr<const detail::PresentationFrame> frame;
            {
                std::scoped_lock lock{_mutex};
                if (_pending.empty()) break;
                frame = _pending.front();
            }
            const auto result = paint(*frame, size);
            if (result && !*result) return {}; // Native slot busy: retry at the next UI poll.
            {
                std::scoped_lock lock{_mutex};
                _pending.pop_front();
            }
            if (!result) return std::unexpected(result.error());
            _last_frame = std::move(frame);
            _dirty = false;
        }
        if (_dirty && _last_frame) {
            const auto result = paint(*_last_frame, size);
            if (!result) return std::unexpected(result.error());
            if (*result) _dirty = false;
        }
        return {};
    } catch (const std::exception &error) {
        return std::unexpected(Error{.code = ErrorCode::execution_failed, .message = error.what()});
    }
}
void Presenter::close() {
    if (!on_window_thread()) throw std::logic_error("closing presentation requires the window thread");
    {
        std::scoped_lock lock{_mutex};
        _closed.store(true);
        _pending.clear();
        _reservations.clear();
    }
    _last_frame.reset();
    _scaled.clear();
    _native.reset();
    _drawable = {};
    _surface = {};
}
} // namespace runes::window_detail
