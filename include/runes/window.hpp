#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <span>
#include <expected>
#include <runes/error.hpp>
#include <runes/presentation/surface.hpp>

namespace runes {

struct WindowSize {
    std::uint32_t width{}, height{};
    bool operator==(const WindowSize &) const = default;
};
enum class WindowPlatform { automatic, x11, wayland };
enum class WindowKey { escape, enter, space, left, right, up, down };
struct WindowOptions {
    std::string title{"Runes"};
    WindowSize size{640, 480}; // Logical window units; framebuffer_size() returns pixels.
    bool resizable{true};
    bool visible{true};
    WindowPlatform platform{WindowPlatform::automatic};
};

// Optional Window component. All operations, moves and destruction belong to
// the process's window thread (the main thread on macOS). Keep the Window alive
// until its swapchains and their submissions have been released.
class Window {
    struct Impl;
    std::unique_ptr<Impl> _impl;
    [[nodiscard]] Impl &impl() const;

  public:
    explicit Window(WindowOptions options = {});
    ~Window();
    Window(Window &&) noexcept;
    Window &operator=(Window &&) noexcept;
    Window(const Window &) = delete;
    Window &operator=(const Window &) = delete;

    // Poll once per UI iteration for every Window; clears previous key presses.
    // With no live windows this does not initialize the windowing system.
    static void poll_events();
    [[nodiscard]] NativeSurface surface() const;
    [[nodiscard]] WindowSize size() const;
    [[nodiscard]] WindowSize framebuffer_size() const;
    [[nodiscard]] bool should_close() const;
    [[nodiscard]] bool key_pressed(WindowKey key) const;
    // Synchronous software presentation, independent of a Device or graphics
    // API. Input is borrowed, top-down opaque RGBA8; stride 0 means width*4.
    // Bilinear scaling targets framebuffer pixels. The last presented frame
    // is retained for resize/expose repaint. Hidden/minimized windows and
    // exhausted Wayland buffers return false without waiting for a drawable.
    [[nodiscard]] std::expected<bool, Error> present_rgba8(std::span<const std::uint8_t>, WindowSize source,
                                                           std::size_t stride = 0);
    void request_close(); // Marks a request; destruction remains explicit.
    void resize(WindowSize size);
    void minimize();
    void restore();
};

} // namespace runes
