#include <runes/gui/window.hpp>
#include "../src/gui/presenter.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <thread>
#include <vector>
#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#elif !defined(__APPLE__)
#include <X11/Xlib.h>
#include <X11/Xutil.h>
#endif

namespace {
void check(bool condition, const char *message) {
    if (!condition) throw std::runtime_error(message);
}
template <typename Predicate> void until(Predicate predicate, const char *message) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while (!predicate() && std::chrono::steady_clock::now() < deadline) {
        runes::Window::poll_events();
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    check(predicate(), message);
}
bool handoff(runes::Window &window, std::span<const std::uint8_t> pixels, runes::WindowSize size) {
    auto target = window.surface().presentation;
    if (target->closed()) return false;
    const auto configured = target->configure({size.width, size.height, false, 3});
    if (!configured) throw std::runtime_error(configured.error().describe());
    auto reserved = target->reserve({size.width, size.height});
    if (!reserved) throw std::runtime_error(reserved.error().describe());
    if (!*reserved) return false;
    (*reserved)->pixels.assign(pixels.begin(), pixels.end());
    const auto queued = target->enqueue(*reserved);
    if (!queued) throw std::invalid_argument(queued.error().describe());
    runes::Window::poll_events();
    return true;
}
void software_scaling() {
    const std::array<std::uint8_t, 24> pixels{255, 0, 0,   0, 0,   255, 0,   0, 99, 99, 99, 99,
                                              0,   0, 255, 0, 255, 255, 255, 0, 99, 99, 99, 99};
    std::vector<std::uint8_t> output;
    runes::window_detail::resize_rgba8(pixels, {2, 2}, 12, {3, 3}, output);
    check(output.size() == 36 && output[0] == 255 && output[8 + 1] == 255 && output[24 + 2] == 255,
          "software scaling changed top-down corner orientation or read row padding");
    check(output[16] == 128 && output[17] == 128 && output[18] == 128 && output[19] == 255,
          "software scaling does not interpolate the pixel centre or force opaque alpha");
    runes::window_detail::resize_rgba8(pixels, {2, 2}, 12, {2, 2}, output);
    check(output.size() == 16 && output[8 + 2] == 255 && output[12] == 255 && output[15] == 255,
          "unscaled software copy retained padding or input alpha");
}
void software_color(runes::Window &window) {
    const auto surface = window.surface();
    const auto size = window.framebuffer_size();
#ifdef _WIN32
    const auto hwnd = static_cast<HWND>(surface.handle);
    const auto dc = GetDC(hwnd);
    GdiFlush();
    const auto pixel = GetPixel(dc, size.width / 2, size.height / 2);
    ReleaseDC(hwnd, dc);
    check(pixel == RGB(240, 64, 16), "software GDI pixels or retained resize frame changed");
#elif !defined(__APPLE__)
    if (surface.kind != runes::SurfaceKind::xlib_window) return;
    auto *display = static_cast<::Display *>(surface.display);
    XSync(display, False);
    auto *image = XGetImage(display, surface.window_id, size.width / 2, size.height / 2, 1, 1, AllPlanes, ZPixmap);
    check(image != nullptr, "software X11 readback failed");
    const auto pixel = XGetPixel(image, 0, 0);
    const auto channel = [pixel](unsigned long mask) {
        const auto low = mask & (~mask + 1);
        return static_cast<unsigned>(((pixel & mask) / low) * 255 / (mask / low));
    };
    const auto red = channel(image->red_mask), green = channel(image->green_mask), blue = channel(image->blue_mask);
    XDestroyImage(image);
    check(red == 240 && green == 64 && blue == 16, "software X11 pixels or retained resize frame changed");
#endif
}
} // namespace
int main(int argc, char **argv) {
    try {
        using namespace runes;
        using Window = runes::Window;
        software_scaling();
        auto platform = WindowPlatform::automatic;
        if (argc == 2) {
            const std::string name{argv[1]};
            if (name == "x11")
                platform = WindowPlatform::x11;
            else if (name == "wayland")
                platform = WindowPlatform::wayland;
            else
                throw std::invalid_argument("expected x11 or wayland");
        }
        Window::poll_events(); // Does not initialize a window system.
        bool rejected = false;
        try {
            Window invalid{{.size = {0, 10}}};
        } catch (const std::invalid_argument &) {
            rejected = true;
        }
        check(rejected, "zero window size was accepted");
        std::optional<Window> survivor;
        {
            Window first{{.title = "Runes first", .size = {320, 240}, .platform = platform}};
            survivor.emplace(WindowOptions{.title = "Runes second", .size = {360, 280}, .platform = platform});
            Window::poll_events();
            check(first.surface().kind != SurfaceKind::none, "missing native surface");
            check(first.size() == WindowSize{320, 240}, "logical size changed");
            check(!first.should_close() && !survivor->should_close(), "new window is closed");
#ifndef __APPLE__
            std::vector<std::uint8_t> rgba(16 * 12 * 4, 0);
            for (std::size_t i = 0; i < rgba.size(); i += 4) {
                rgba[i] = 240;
                rgba[i + 1] = 64;
                rgba[i + 2] = 16;
            }
            until([&] { return handoff(*survivor, rgba, {16, 12}); }, "software frame was not presented");
            software_color(*survivor);
            rejected = false;
            try {
                (void)handoff(*survivor, std::span<const std::uint8_t>{rgba}.first(8), {16, 12});
            } catch (const std::invalid_argument &) {
                rejected = true;
            }
            check(rejected, "truncated software frame accepted");
            // Borrowed bytes can be overwritten as soon as presentation returns.
            std::fill(rgba.begin(), rgba.end(), 0);
#endif
            bool wrong_thread_rejected = false;
            std::thread worker([&] {
                try {
                    (void)first.size();
                } catch (const std::logic_error &) {
                    wrong_thread_rejected = true;
                }
            });
            worker.join();
            check(wrong_thread_rejected, "window accepted a foreign thread");
            first.request_close();
            check(first.should_close() && first.framebuffer_size() == WindowSize{}, "close request not observed");
#ifndef __APPLE__
            check(handoff(first, rgba, {16, 12}) == false, "closed window accepted a software frame");
#endif
            check(!survivor->should_close(), "closing one window closed another");
        }
        Window::poll_events();
        check(survivor->framebuffer_size().width > 0, "destroying one window terminated the window system");
        survivor->resize({480, 320});
        until([&] { return survivor->size() == WindowSize{480, 320}; }, "resize failed");
        Window::poll_events();
#ifndef __APPLE__
        software_color(*survivor);
#endif
        Window moved{std::move(*survivor)};
        survivor.reset();
        check(!moved.should_close() && moved.size() == WindowSize{480, 320}, "move lost window ownership");
        {
            Window hidden{{.title = "Runes hidden", .size = {320, 240}, .visible = false, .platform = platform}};
            check(hidden.framebuffer_size() == WindowSize{}, "hidden window was drawable");
#ifndef __APPLE__
            const std::array<std::uint8_t, 4> pixel{0, 0, 255, 255};
            check(handoff(hidden, pixel, {1, 1}) == false, "hidden window accepted a software frame");
#endif
            check(!hidden.should_close(), "hidden window reported closed");
        }
        std::cout << "Window lifecycle, two windows, move, sizes and thread contract passed\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
