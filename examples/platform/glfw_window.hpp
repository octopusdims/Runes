#pragma once
#include <runes/runtime/rhi/swapchain_interface.hpp>
#define GLFW_INCLUDE_NONE
#include <GLFW/glfw3.h>
#include <string_view>

namespace runes::examples {
// The window must outlive the swapchain and any retained presentation commands.
class GlfwWindow {
    GLFWwindow *_window{};

  public:
    GlfwWindow(int width, int height, const char *title, std::string_view platform = {});
    ~GlfwWindow();
    GlfwWindow(const GlfwWindow &) = delete;
    GlfwWindow &operator=(const GlfwWindow &) = delete;
    GLFWwindow *get() const noexcept { return _window; }
    NativeSurface surface() const;
};
} // namespace runes::examples
