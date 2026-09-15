#include <runes/window.hpp>
#include <chrono>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <thread>

namespace {
void check(bool condition, const char *message) {
    if (!condition) throw std::runtime_error(message);
}
template<typename Predicate>
void until(Predicate predicate, const char *message) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while (!predicate() && std::chrono::steady_clock::now() < deadline) {
        runes::Window::poll_events();
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    check(predicate(), message);
}
}
int main(int argc, char **argv) {
    try {
        using namespace runes;
        auto platform = WindowPlatform::automatic;
        if (argc == 2) {
            const std::string name{argv[1]};
            if (name == "x11") platform = WindowPlatform::x11;
            else if (name == "wayland") platform = WindowPlatform::wayland;
            else throw std::invalid_argument("expected x11 or wayland");
        }
        Window::poll_events(); // Does not initialize a window system.
        bool rejected = false;
        try { Window invalid{{.size = {0, 10}}}; }
        catch (const std::invalid_argument &) { rejected = true; }
        check(rejected, "zero window size was accepted");
        std::optional<Window> survivor;
        {
            Window first{{.title = "Runes first", .size = {320, 240}, .platform = platform}};
            survivor.emplace(WindowOptions{.title = "Runes second", .size = {360, 280}, .platform = platform});
            Window::poll_events();
            check(first.surface().kind != SurfaceKind::none, "missing native surface");
            check(first.size() == WindowSize{320, 240}, "logical size changed");
            check(!first.should_close() && !survivor->should_close(), "new window is closed");
            bool wrong_thread_rejected = false;
            std::thread worker([&] {
                try { (void)first.size(); }
                catch (const std::logic_error &) { wrong_thread_rejected = true; }
            });
            worker.join();
            check(wrong_thread_rejected, "window accepted a foreign thread");
            first.request_close();
            check(first.should_close() && first.framebuffer_size() == WindowSize{}, "close request not observed");
            check(!survivor->should_close(), "closing one window closed another");
        }
        Window::poll_events();
        check(survivor->framebuffer_size().width > 0, "destroying one window terminated the window system");
        survivor->resize({480, 320});
        until([&] { return survivor->size() == WindowSize{480, 320}; }, "resize failed");
        Window moved{std::move(*survivor)};
        survivor.reset();
        check(!moved.should_close() && moved.size() == WindowSize{480, 320}, "move lost window ownership");
        {
            Window hidden{{.title = "Runes hidden", .size = {320, 240}, .visible = false, .platform = platform}};
            check(hidden.framebuffer_size() == WindowSize{}, "hidden window was drawable");
            check(!hidden.should_close(), "hidden window reported closed");
        }
        std::cout << "Window lifecycle, two windows, move, sizes and thread contract passed\n";
        return 0;
    } catch (const std::exception &error) { std::cerr << error.what() << '\n'; return 1; }
}
