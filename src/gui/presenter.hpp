#pragma once
#include <runes/gui/window.hpp>
#include <runes/runtime/rhi/presentation_interface.hpp>
#include <atomic>
#include <deque>
#include <functional>
#include <mutex>
#include <span>
#include <thread>

namespace runes::window_detail {
void resize_rgba8(std::span<const std::uint8_t>, WindowSize source, std::size_t stride, WindowSize destination,
                  std::vector<std::uint8_t> &output);
class NativePresenter {
  public:
    virtual ~NativePresenter() = default;
    virtual std::expected<bool, Error> present(std::span<const std::uint8_t>, WindowSize) = 0;
    virtual bool available() const noexcept { return true; }

  protected:
    static std::unexpected<Error> failure(std::string message) {
        return std::unexpected(Error{.code = ErrorCode::execution_failed, .message = std::move(message)});
    }
};
std::unique_ptr<NativePresenter> make_win32_presenter(NativeSurface);
std::unique_ptr<NativePresenter> make_x11_presenter(NativeSurface);
std::unique_ptr<NativePresenter> make_wayland_presenter(NativeSurface, std::uint32_t buffer_count);

class Presenter final : public detail::PresentationTarget {
    struct Reservation {
        std::weak_ptr<detail::PresentationFrame> frame;
        bool handed_off{};
    };
    NativeSurface _surface;
    std::function<WindowSize()> _drawable;
    std::unique_ptr<NativePresenter> _native;
    const std::thread::id _owner{std::this_thread::get_id()};
    mutable std::mutex _mutex;
    std::atomic_bool _closed{};
    std::vector<Reservation> _reservations;
    std::deque<std::shared_ptr<const detail::PresentationFrame>> _pending;
    std::shared_ptr<const detail::PresentationFrame> _last_frame;
    std::vector<std::uint8_t> _scaled;
    std::uint32_t _capacity{};
    bool _dirty{};
    std::expected<bool, Error> paint(const detail::PresentationFrame &, WindowSize);
    bool on_window_thread() const noexcept;

  public:
    Presenter(NativeSurface, std::function<WindowSize()>, std::unique_ptr<NativePresenter> = {});
    ~Presenter() override;
    std::expected<void, Error> configure(SwapchainOptions) override;
    std::expected<std::shared_ptr<detail::PresentationFrame>, Error> reserve(detail::FrameExtent) override;
    std::expected<void, Error> enqueue(std::shared_ptr<const detail::PresentationFrame>) override;
    bool closed() const noexcept override { return _closed.load(); }
    std::expected<void, Error> poll();
    void invalidate() noexcept { _dirty = true; }
    void close();
};
} // namespace runes::window_detail
