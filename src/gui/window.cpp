#include <runes/gui/window.hpp>
#include "presenter.hpp"

#define GLFW_INCLUDE_NONE
#include <GLFW/glfw3.h>
#if defined(_WIN32)
#define GLFW_EXPOSE_NATIVE_WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#elif defined(__APPLE__)
#define GLFW_EXPOSE_NATIVE_COCOA
#include <pthread.h>
#else
#define GLFW_EXPOSE_NATIVE_X11
#define GLFW_EXPOSE_NATIVE_WAYLAND
#endif
#include <GLFW/glfw3native.h>
#include <algorithm>
#include <array>
#include <limits>
#include <stdexcept>
#include <thread>
#include <vector>

namespace runes {
#ifdef __APPLE__
namespace window_detail {
void *cocoa_view(void *window);
}
#endif
namespace {
void require_window_thread() {
#ifdef __APPLE__
    if (!pthread_main_np()) throw std::logic_error("Window requires the main thread");
#endif
    static const auto owner = std::this_thread::get_id();
    if (std::this_thread::get_id() != owner) throw std::logic_error("Window operations require the window thread");
}
void validate_size(WindowSize size) {
    constexpr auto limit = static_cast<std::uint32_t>(std::numeric_limits<int>::max());
    if (!size.width || !size.height || size.width > limit || size.height > limit)
        throw std::invalid_argument("window size must be positive and fit native dimensions");
}
std::runtime_error glfw_error(const char *operation) {
    const char *message{};
    glfwGetError(&message);
    return std::runtime_error(std::string{operation} + ": " + (message ? message : "GLFW failed"));
}
int native_platform(WindowPlatform platform) {
    switch (platform) {
    case WindowPlatform::automatic:
        return GLFW_ANY_PLATFORM;
    case WindowPlatform::x11:
        return GLFW_PLATFORM_X11;
    case WindowPlatform::wayland:
        return GLFW_PLATFORM_WAYLAND;
    }
    throw std::invalid_argument("unknown window platform");
}
struct WindowSystem {
    std::vector<GLFWwindow *> windows;
    explicit WindowSystem(int platform) {
        glfwInitHint(GLFW_PLATFORM, platform);
        if (!glfwInit()) throw glfw_error("initialize window system");
    }
    ~WindowSystem() { glfwTerminate(); }
};
std::weak_ptr<WindowSystem> system;
std::shared_ptr<WindowSystem> acquire_system(WindowPlatform platform) {
    require_window_thread();
    const int selected = native_platform(platform);
    if (auto existing = system.lock()) {
        if (selected != GLFW_ANY_PLATFORM && selected != glfwGetPlatform())
            throw std::invalid_argument("all live windows must use the same platform");
        return existing;
    }
    auto created = std::make_shared<WindowSystem>(selected);
    system = created;
    return created;
}
constexpr std::array keys{GLFW_KEY_ESCAPE, GLFW_KEY_ENTER, GLFW_KEY_SPACE, GLFW_KEY_LEFT,
                          GLFW_KEY_RIGHT,  GLFW_KEY_UP,    GLFW_KEY_DOWN};
WindowSize drawable_size(GLFWwindow *window) {
    if (glfwWindowShouldClose(window) || glfwGetWindowAttrib(window, GLFW_ICONIFIED) ||
        !glfwGetWindowAttrib(window, GLFW_VISIBLE))
        return {};
    int width{}, height{};
    glfwGetFramebufferSize(window, &width, &height);
    return {static_cast<std::uint32_t>(std::max(width, 0)), static_cast<std::uint32_t>(std::max(height, 0))};
}
NativeSurface native_surface(GLFWwindow *window) {
#ifdef _WIN32
    return {.kind = SurfaceKind::win32_window, .handle = glfwGetWin32Window(window)};
#elif defined(__APPLE__)
    return {.kind = SurfaceKind::cocoa_view, .handle = window_detail::cocoa_view(glfwGetCocoaWindow(window))};
#else
    if (glfwGetPlatform() == GLFW_PLATFORM_WAYLAND)
        return {.kind = SurfaceKind::wayland_surface,
                .handle = glfwGetWaylandWindow(window),
                .display = glfwGetWaylandDisplay()};
    return {.kind = SurfaceKind::xlib_window, .display = glfwGetX11Display(), .window_id = glfwGetX11Window(window)};
#endif
}
} // namespace

struct Window::Impl {
    std::shared_ptr<WindowSystem> context;
    GLFWwindow *window{};
    std::array<bool, keys.size()> pressed{};
    std::shared_ptr<window_detail::Presenter> presenter;
    explicit Impl(const WindowOptions &options) : context{acquire_system(options.platform)} {
        glfwDefaultWindowHints();
        glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
        glfwWindowHint(GLFW_RESIZABLE, options.resizable);
        glfwWindowHint(GLFW_VISIBLE, options.visible);
        window = glfwCreateWindow(static_cast<int>(options.size.width), static_cast<int>(options.size.height),
                                  options.title.c_str(), nullptr, nullptr);
        if (!window) throw glfw_error("create window");
        try {
            presenter = std::make_shared<window_detail::Presenter>(native_surface(window),
                                                                   [window = window] { return drawable_size(window); });
            context->windows.push_back(window);
        } catch (...) {
            glfwDestroyWindow(window);
            throw;
        }
        glfwSetWindowUserPointer(window, this);
        glfwSetWindowRefreshCallback(window, [](GLFWwindow *window) {
            static_cast<Impl *>(glfwGetWindowUserPointer(window))->presenter->invalidate();
        });
        glfwSetFramebufferSizeCallback(window, [](GLFWwindow *window, int, int) {
            static_cast<Impl *>(glfwGetWindowUserPointer(window))->presenter->invalidate();
        });
        glfwSetKeyCallback(window, [](GLFWwindow *window, int key, int, int action, int) {
            if (action != GLFW_PRESS) return;
            auto &self = *static_cast<Impl *>(glfwGetWindowUserPointer(window));
            for (std::size_t i = 0; i != keys.size(); ++i)
                if (key == keys[i]) self.pressed[i] = true;
        });
    }
    ~Impl() {
        require_window_thread();
        std::erase(context->windows, window);
        presenter->close();
        presenter.reset();
        glfwDestroyWindow(window);
    }
};

Window::Window(WindowOptions options) {
    require_window_thread();
    validate_size(options.size);
    if (options.title.find('\0') != std::string::npos)
        throw std::invalid_argument("window title contains a null character");
    _impl = std::make_unique<Impl>(options);
}
Window::~Window() = default;
Window::Window(Window &&other) noexcept {
    require_window_thread();
    _impl = std::move(other._impl);
}
Window &Window::operator=(Window &&other) noexcept {
    require_window_thread();
    _impl = std::move(other._impl);
    return *this;
}
Window::Impl &Window::impl() const {
    require_window_thread();
    if (!_impl) throw std::logic_error("window was moved from");
    return *_impl;
}
void Window::poll_events() {
    require_window_thread();
    if (auto active = system.lock()) {
        for (auto window : active->windows) static_cast<Impl *>(glfwGetWindowUserPointer(window))->pressed.fill(false);
        glfwPollEvents();
        for (auto window : active->windows) {
            auto &state = *static_cast<Impl *>(glfwGetWindowUserPointer(window));
            if (glfwWindowShouldClose(window)) state.presenter->close();
            const auto result = state.presenter->poll();
            if (!result) throw std::runtime_error(result.error().describe());
        }
    }
}
NativeSurface Window::surface() const {
    auto &state = impl();
    auto surface = native_surface(state.window);
    surface.presentation = state.presenter;
    return surface;
}
WindowSize Window::size() const {
    int width{}, height{};
    glfwGetWindowSize(impl().window, &width, &height);
    return {static_cast<std::uint32_t>(std::max(width, 0)), static_cast<std::uint32_t>(std::max(height, 0))};
}
WindowSize Window::framebuffer_size() const { return drawable_size(impl().window); }
bool Window::should_close() const { return glfwWindowShouldClose(impl().window); }
bool Window::key_pressed(WindowKey key) const {
    const auto &state = impl();
    const auto index = static_cast<std::size_t>(key);
    return index < state.pressed.size() && state.pressed[index];
}
void Window::request_close() {
    auto &state = impl();
    glfwSetWindowShouldClose(state.window, GLFW_TRUE);
    state.presenter->close();
}
void Window::resize(WindowSize size) {
    auto window = impl().window;
    validate_size(size);
    if (glfwWindowShouldClose(window)) return;
    if (!glfwGetWindowAttrib(window, GLFW_RESIZABLE)) throw std::logic_error("window is not resizable");
    glfwSetWindowSize(window, static_cast<int>(size.width), static_cast<int>(size.height));
}
void Window::minimize() { glfwIconifyWindow(impl().window); }
void Window::restore() { glfwRestoreWindow(impl().window); }
} // namespace runes
