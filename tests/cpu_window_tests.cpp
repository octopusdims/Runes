#include <runes/backends/cpu.hpp>
#include <runes/gui/window.hpp>
#include <runes/runtime/rhi/completion_source.hpp>
#include <chrono>
#include <iostream>
#include <stdexcept>
#include <thread>
#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#elif !defined(__APPLE__)
#include <X11/Xlib.h>
#include <X11/Xutil.h>
#endif

using namespace runes;
namespace {
void check(bool value, const char *message) {
    if (!value) throw std::runtime_error(message);
}
template <typename T> T require(std::expected<T, Error> value) {
    if (!value) throw std::runtime_error(value.error().describe());
    if constexpr (!std::is_void_v<T>) return std::move(*value);
}
template <typename Predicate> void until(Predicate predicate, const char *message) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (!predicate() && std::chrono::steady_clock::now() < deadline) {
        runes::Window::poll_events();
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    check(predicate(), message);
}
bool painted(runes::Window &window, bool red) {
    auto surface = window.surface();
    const auto size = window.framebuffer_size();
#ifdef _WIN32
    const auto hwnd = static_cast<HWND>(surface.handle);
    const auto dc = GetDC(hwnd);
    GdiFlush();
    const auto color = GetPixel(dc, size.width / 2, size.height / 2);
    ReleaseDC(hwnd, dc);
    return color == (red ? RGB(255, 0, 0) : RGB(0, 0, 255));
#elif !defined(__APPLE__)
    if (surface.kind != SurfaceKind::xlib_window) return true;
    auto *display = static_cast<::Display *>(surface.display);
    XSync(display, False);
    auto *image = XGetImage(display, surface.window_id, size.width / 2, size.height / 2, 1, 1, AllPlanes, ZPixmap);
    check(image != nullptr, "CPU X11 readback failed");
    const auto color = XGetPixel(image, 0, 0);
    const bool matched = (color & image->red_mask) == (red ? image->red_mask : 0) &&
                         (color & image->blue_mask) == (red ? 0 : image->blue_mask) && !(color & image->green_mask);
    XDestroyImage(image);
    return matched;
#else
    return true;
#endif
}
void contracts(WindowPlatform platform) {
    auto device = require(cpu::create_device({.worker_threads = 2}));
    if (!device.capabilities().presentation) return;
    runes::Window window{{.title = "CPU Swapchain", .size = {160, 120}, .platform = platform}};
    auto chain = require(device.create_swapchain(window.surface(), {160, 120, false, 3}));
    // Initial black frame maps Wayland before any kernel is compiled.
    runes::Window::poll_events();
    until([&] { return window.framebuffer_size().width > 0; }, "initial CPU frame did not map the window");
    auto stream = require(device.create_stream());
    auto texture = device.create_texture2d<float4>(2, 2);
    const std::array<float4, 4> red{float4{1, 0, 0, 1}, float4{1, 0, 0, 1}, float4{1, 0, 0, 1}, float4{1, 0, 0, 1}};
    const std::array<float4, 4> blue{float4{0, 0, 1, 1}, float4{0, 0, 1, 1}, float4{0, 0, 1, 1}, float4{0, 0, 1, 1}};
    CommandEncoder commands;
    require(commands.upload(texture, std::span{red}));
    until([&] { return require(commands.present(chain, texture)); }, "CPU frame reservation unavailable");
    require(commands.upload(texture, std::span{blue}));
    auto submission = require(stream.submit(std::move(commands)));
    check(submission.wait_for(std::chrono::seconds(5)), "CPU Submission required UI event pumping");
    require(submission.wait());
    // Source was overwritten in the same stream before UI reads the owned frame.
    runes::Window::poll_events();
    until([&] { return painted(window, true); }, "CPU source reuse changed its pending red frame");
    window.resize({251, 183});
    until([&] { return window.size() == WindowSize{251, 183}; }, "CPU window resize failed");
    runes::Window::poll_events();
    until([&] { return painted(window, true); }, "CPU resize lost the retained frame");
    auto size = window.framebuffer_size();
    require(chain.resize(size.width, size.height));
    CommandEncoder next;
    until([&] { return require(next.present(chain, texture)); }, "CPU second reservation unavailable");
    require(require(stream.submit(std::move(next))).wait());
    runes::Window::poll_events();
    until([&] { return painted(window, false); }, "CPU second frame was reordered");
    detail::CompletionSource gate{require(device.implementation()->create_completion_source())};
    CommandEncoder delayed;
    require(delayed.wait(gate.submission().event()));
    until([&] { return require(delayed.present(chain, texture)); }, "CPU closing frame reservation unavailable");
    auto pending = require(stream.submit(std::move(delayed)));
    window.request_close();
    gate.finish();
    require(pending.wait());
    CommandEncoder closed;
    check(!require(closed.present(chain, texture)), "closed window accepted a CPU frame");
    runes::Window hidden{{.title = "CPU hidden", .size = {100, 80}, .visible = false, .platform = platform}};
    auto hidden_chain = require(device.create_swapchain(hidden.surface(), {100, 80}));
    CommandEncoder hidden_commands;
    check(!require(hidden_commands.present(hidden_chain, texture)), "hidden window accepted a CPU frame");
}
} // namespace
int main(int argc, char **argv) {
    try {
        auto platform = WindowPlatform::automatic;
        if (argc == 2) {
            const std::string argument{argv[1]};
            if (argument == "x11")
                platform = WindowPlatform::x11;
            else if (argument == "wayland")
                platform = WindowPlatform::wayland;
            else
                throw std::invalid_argument("expected x11 or wayland");
        }
        contracts(platform);
        std::cout << "CPU native presentation, texture reuse and close passed\n";
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
