#pragma once

#include <cstdint>

namespace runes {

// The windowing system owns its native view; only this opaque, tagged bridge
// crosses into the backend. No Objective-C or graphics API types are public.
enum class SurfaceKind : std::uint8_t { none, cocoa_view };
struct NativeSurface {
    SurfaceKind kind{SurfaceKind::none};
    void *handle{nullptr};
};

struct SwapchainOptions {
    std::uint32_t width{1}, height{1}; // Drawable pixels, not window points.
    bool vsync{true};
    std::uint32_t buffer_count{3};
};

} // namespace runes
