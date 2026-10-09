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
} // namespace

struct Window::Impl {
    std::shared_ptr<WindowSystem> context;
    GLFWwindow *window{};
    std::array<bool, keys.size()> pressed{};
    std::unique_ptr<window_detail::SoftwareSurface> software;
    std::vector<std::uint8_t> last_frame, scaled_frame;
    WindowSize source_size{};
    bool software_dirty{};
    std::expected<bool, Error> paint(std::span<const std::uint8_t> pixels, WindowSize source, std::size_t stride) {
        const auto size = drawable_size(window);
        if (!size.width || !size.height) return false;
        window_detail::resize_rgba8(pixels, source, stride, size, scaled_frame);
        auto presented = software->present(scaled_frame, size);
        if (presented && *presented) software_dirty = false;
        return presented;
    }
    explicit Impl(const WindowOptions &options) : context{acquire_system(options.platform)} {
        glfwDefaultWindowHints();
        glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
        glfwWindowHint(GLFW_RESIZABLE, options.resizable);
        glfwWindowHint(GLFW_VISIBLE, options.visible);
        window = glfwCreateWindow(static_cast<int>(options.size.width), static_cast<int>(options.size.height),
                                  options.title.c_str(), nullptr, nullptr);
        if (!window) throw glfw_error("create window");
        try {
            context->windows.push_back(window);
        } catch (...) {
            glfwDestroyWindow(window);
            throw;
        }
        glfwSetWindowUserPointer(window, this);
        glfwSetWindowRefreshCallback(window, [](GLFWwindow *window) {
            static_cast<Impl *>(glfwGetWindowUserPointer(window))->software_dirty = true;
        });
        glfwSetFramebufferSizeCallback(window, [](GLFWwindow *window, int, int) {
            static_cast<Impl *>(glfwGetWindowUserPointer(window))->software_dirty = true;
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
        software.reset();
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
Window::Window(Window &&) noexcept = default;
Window &Window::operator=(Window &&) noexcept = default;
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
            if (state.software && state.software_dirty && !state.last_frame.empty()) {
                auto result =
                    state.paint(state.last_frame, state.source_size, std::size_t(state.source_size.width) * 4);
                if (!result) throw std::runtime_error(result.error().describe());
            }
        }
    }
}
NativeSurface Window::surface() const {
    const auto window = impl().window;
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
WindowSize Window::size() const {
    int width{}, height{};
    glfwGetWindowSize(impl().window, &width, &height);
    return {static_cast<std::uint32_t>(std::max(width, 0)), static_cast<std::uint32_t>(std::max(height, 0))};
}
WindowSize Window::framebuffer_size() const { return drawable_size(impl().window); }
std::expected<bool, Error> Window::present_rgba8(std::span<const std::uint8_t> pixels, WindowSize source,
                                                 std::size_t stride) {
    auto &state = impl();
    validate_size(source);
    const auto row = std::uint64_t(source.width) * 4;
    if (!stride) stride = static_cast<std::size_t>(row);
    if (stride < row || stride > std::numeric_limits<std::size_t>::max() / source.height ||
        pixels.size() < stride * (source.height - 1) + row)
        throw std::invalid_argument("software frame stride or storage does not cover its dimensions");
    const auto size = drawable_size(state.window);
    if (!size.width || !size.height) return false;
    try {
        if (!state.software) state.software = std::make_unique<window_detail::SoftwareSurface>(surface());
        auto presented = state.paint(pixels, source, stride);
        if (presented && *presented) {
            state.last_frame.resize(static_cast<std::size_t>(row) * source.height);
            for (unsigned y = 0; y < source.height; ++y)
                std::copy_n(pixels.data() + std::size_t(y) * stride, row,
                            state.last_frame.data() + std::size_t(y) * row);
            state.source_size = source;
        }
        return presented;
    } catch (const std::exception &error) {
        return std::unexpected(Error{.code = ErrorCode::execution_failed, .message = error.what()});
    }
}
bool Window::should_close() const { return glfwWindowShouldClose(impl().window); }
bool Window::key_pressed(WindowKey key) const {
    const auto &state = impl();
    const auto index = static_cast<std::size_t>(key);
    return index < state.pressed.size() && state.pressed[index];
}
void Window::request_close() { glfwSetWindowShouldClose(impl().window, GLFW_TRUE); }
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
