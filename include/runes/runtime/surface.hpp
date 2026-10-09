#pragma once

#include <cstdint>
#include <memory>

namespace runes {

namespace detail {
class PresentationTarget;
}

// The windowing system owns its native view; only this opaque, tagged bridge
// crosses into the backend. No Objective-C or graphics API types are public.
enum class SurfaceKind : std::uint8_t { none, cocoa_view, win32_window, xlib_window, wayland_surface };
struct NativeSurface {
    SurfaceKind kind{SurfaceKind::none};
    void *handle{nullptr};
    void *display{nullptr};     // Xlib Display* or Wayland wl_display*.
    std::uint64_t window_id{0}; // X11 Window; pointer handles use handle instead.
    // Optional software presentation bridge. Native handles above stay borrowed;
    // this object can outlive them and reports closure without using the window.
    std::shared_ptr<detail::PresentationTarget> presentation;
};

struct SwapchainOptions {
    std::uint32_t width{1}, height{1}; // Drawable pixels, not window points.
    bool vsync{true};
    std::uint32_t buffer_count{3};
};

} // namespace runes
