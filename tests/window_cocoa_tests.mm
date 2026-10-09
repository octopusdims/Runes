#include <runes/gui/window.hpp>
#include <chrono>
#include <iostream>
#include <stdexcept>
#include <thread>
#import <AppKit/AppKit.h>

namespace {
void check(bool condition, const char *message) {
    if (!condition) throw std::runtime_error(message);
}
template <typename Predicate> void until(runes::Window &window, Predicate predicate) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while (!predicate() && std::chrono::steady_clock::now() < deadline) {
        runes::Window::poll_events();
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    check(predicate(), "native window state did not settle");
}
} // namespace

int main() {
    @autoreleasepool {
        try {
            {
                runes::Window window{{.title = "Runes native test", .size = {96, 64}}};
                check((runes::Window::poll_events(), !window.should_close()), "new window is closed");
                auto surface = window.surface();
                check(surface.kind == runes::SurfaceKind::cocoa_view && surface.handle,
                      "window did not expose a Cocoa view");
                NSView *view = (__bridge NSView *)surface.handle;
                window.resize({173, 91});
                runes::Window::poll_events();
                const auto backing = [view convertRectToBacking:view.bounds];
                const auto [width, height] = window.framebuffer_size();
                check(view.bounds.size.width == 173 && view.bounds.size.height == 91,
                      "resize did not set the content size in points");
                check(width == backing.size.width && height == backing.size.height,
                      "drawable size ignored the backing scale");
                [view.window miniaturize:nil];
                until(window, [&] { return view.window.miniaturized; });
                check(!window.should_close() && window.framebuffer_size().width == 0,
                      "minimized window was closed or remained drawable");
                [view.window deminiaturize:nil];
                until(window, [&] { return !view.window.miniaturized; });
                check(window.framebuffer_size().width == width, "restore lost drawable size");
                [view.window performClose:nil];
                check(!(runes::Window::poll_events(), !window.should_close()), "native close did not stop the preview");
            }
            {
                runes::Window window{{.title = "Runes native test", .size = {96, 64}}};
                check((runes::Window::poll_events(), !window.should_close()), "reopening a preview failed");
                NSView *view = (__bridge NSView *)window.surface().handle;
                NSEvent *escape = [NSEvent keyEventWithType:NSEventTypeKeyDown
                                                   location:NSZeroPoint
                                              modifierFlags:0
                                                  timestamp:0
                                               windowNumber:view.window.windowNumber
                                                    context:nil
                                                 characters:@"\x1b"
                                charactersIgnoringModifiers:@"\x1b"
                                                  isARepeat:NO
                                                    keyCode:53];
                [NSApp postEvent:escape atStart:YES];
                runes::Window::poll_events();
                check(window.key_pressed(runes::WindowKey::escape), "Escape was not reported through the event loop");
                check(!window.should_close(), "Window imposed an application Escape policy");
            }
            {
                runes::Window window{{.title = "Runes native test", .size = {96, 64}}};
                check((runes::Window::poll_events(), !window.should_close()), "reopening before Quit failed");
                [NSApp terminate:nil];
                check(!(runes::Window::poll_events(), !window.should_close()),
                      "Quit did not close the preview and return control to the CLI");
            }
            std::cout << "Cocoa backing pixels, minimize/restore, close, Escape and Quit passed\n";
            return 0;
        } catch (const std::exception &error) {
            std::cerr << error.what() << '\n';
            return 1;
        }
    }
}
