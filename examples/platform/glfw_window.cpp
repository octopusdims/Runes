#include "glfw_window.hpp"
#ifdef _WIN32
#define GLFW_EXPOSE_NATIVE_WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#else
#define GLFW_EXPOSE_NATIVE_X11
#define GLFW_EXPOSE_NATIVE_WAYLAND
#endif
#include <GLFW/glfw3native.h>
#include <stdexcept>

namespace runes::examples {
GlfwWindow::GlfwWindow(int width, int height, const char *title, std::string_view platform) {
    if (platform == "x11")
        glfwInitHint(GLFW_PLATFORM, GLFW_PLATFORM_X11);
    else if (platform == "wayland")
        glfwInitHint(GLFW_PLATFORM, GLFW_PLATFORM_WAYLAND);
    if (!glfwInit()) {
        const char *message{};
        glfwGetError(&message);
        throw std::runtime_error{message ? message : "GLFW initialization failed"};
    }
    glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
    _window = glfwCreateWindow(width, height, title, nullptr, nullptr);
    if (!_window) {
        glfwTerminate();
        throw std::runtime_error{"GLFW window creation failed"};
    }
}
GlfwWindow::~GlfwWindow() {
    if (_window)
        glfwDestroyWindow(_window);
    glfwTerminate();
}
NativeSurface GlfwWindow::surface() const {
#ifdef _WIN32
    return {.kind = SurfaceKind::win32_window, .handle = glfwGetWin32Window(_window)};
#else
    if (glfwGetPlatform() == GLFW_PLATFORM_WAYLAND)
        return {.kind = SurfaceKind::wayland_surface,
                .handle = glfwGetWaylandWindow(_window),
                .display = glfwGetWaylandDisplay()};
    return {.kind = SurfaceKind::xlib_window,
            .display = glfwGetX11Display(),
            .window_id = glfwGetX11Window(_window)};
#endif
}
} // namespace runes::examples
