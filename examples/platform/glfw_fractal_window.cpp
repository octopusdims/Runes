#include "glfw_window.hpp"
#include "../fractal/fractal.hpp"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>

namespace runes::examples::fractal {
int run_window(std::unique_ptr<Renderer> renderer, Options options) {
    const auto platform = std::getenv("RUNES_GLFW_PLATFORM");
    GlfwWindow window{static_cast<int>(options.width), static_cast<int>(options.height), "Runes Mandelbrot",
                      platform ? platform : ""};
    struct Drain {
        std::unique_ptr<Renderer> &renderer;
        ~Drain() {
            if (!renderer)
                return;
            renderer->metrics->wait_idle();
            (void)renderer->stream.synchronize();
            renderer->metrics->wake = {};
            renderer.reset();
        }
    } drain{renderer};
    auto swapchain = require(renderer->device.create_swapchain(
        window.surface(), {.width = options.width, .height = options.height, .vsync = options.vsync}));
    struct Input {
        Renderer *renderer;
        Swapchain *swapchain;
        double x{}, y{};
    } input{renderer.get(), &swapchain};
    glfwSetWindowUserPointer(window.get(), &input);
    glfwSetKeyCallback(window.get(), [](GLFWwindow *w, int key, int, int action, int) {
        if (action != GLFW_PRESS && action != GLFW_REPEAT)
            return;
        auto &i = *static_cast<Input *>(glfwGetWindowUserPointer(w));
        if (key == GLFW_KEY_ESCAPE)
            glfwSetWindowShouldClose(w, GLFW_TRUE);
        if (key == GLFW_KEY_R)
            i.renderer->reset();
        if (key == GLFW_KEY_SPACE)
            i.renderer->animate = !i.renderer->animate;
        if (key == GLFW_KEY_EQUAL)
            i.renderer->iterations = std::min(4096u, i.renderer->iterations * 2);
        if (key == GLFW_KEY_MINUS)
            i.renderer->iterations = std::max(1u, i.renderer->iterations / 2);
        if (key == GLFW_KEY_LEFT_BRACKET)
            i.renderer->resolution_scale = std::max(.25f, i.renderer->resolution_scale - .25f);
        if (key == GLFW_KEY_RIGHT_BRACKET)
            i.renderer->resolution_scale = std::min(1.f, i.renderer->resolution_scale + .25f);
        if (key == GLFW_KEY_V) {
            if (auto r = i.swapchain->set_vsync(!i.swapchain->options().vsync); !r)
                std::cerr << r.error().describe() << '\n';
        }
    });
    glfwSetCursorPosCallback(window.get(), [](GLFWwindow *w, double x, double y) {
        auto &i = *static_cast<Input *>(glfwGetWindowUserPointer(w));
        if (glfwGetMouseButton(w, GLFW_MOUSE_BUTTON_LEFT) == GLFW_PRESS) {
            int width{}, height{};
            glfwGetWindowSize(w, &width, &height);
            i.renderer->animate = false;
            i.renderer->center_x -= (x - i.x) * i.renderer->span / std::max(1, width);
            i.renderer->center_y -= (y - i.y) * i.renderer->span / std::max(1, width);
        }
        i.x = x;
        i.y = y;
    });
    glfwSetScrollCallback(window.get(), [](GLFWwindow *w, double, double y) {
        auto &i = *static_cast<Input *>(glfwGetWindowUserPointer(w));
        i.renderer->animate = false;
        i.renderer->span = std::clamp(i.renderer->span * std::exp(-y * .1), .0001, 100.);
    });
    renderer->metrics->wake = [] { glfwPostEmptyEvent(); };
    auto previous = Clock::now();
    unsigned frames = 0;
    while (!glfwWindowShouldClose(window.get()) &&
           (!options.frames || frames < options.frames + options.warmup)) {
        glfwPollEvents();
        int width{}, height{};
        glfwGetFramebufferSize(window.get(), &width, &height);
        if (width <= 0 || height <= 0 || renderer->metrics->in_flight >= 2) {
            glfwWaitEventsTimeout(.01);
            continue;
        }
        if (swapchain.options().width != static_cast<unsigned>(width) ||
            swapchain.options().height != static_cast<unsigned>(height))
            require(swapchain.resize(width, height));
        const auto render_width = static_cast<std::uint32_t>(
            std::clamp(double(width) * renderer->resolution_scale, 16.0, 4096.0));
        const auto render_height = static_cast<std::uint32_t>(
            std::clamp(double(height) * renderer->resolution_scale, 16.0, 4096.0));
        renderer->resize(render_width, render_height);
        auto now = Clock::now();
        renderer->advance(std::chrono::duration<double>(now - previous).count());
        previous = now;
        if (renderer->draw(&swapchain, frames >= options.warmup))
            ++frames;
        else
            glfwWaitEventsTimeout(.001);
        {
            std::scoped_lock lock{renderer->metrics->mutex};
            if (!renderer->metrics->error.empty())
                throw std::runtime_error{renderer->metrics->error};
        }
    }
    renderer->metrics->wait_idle();
    require(renderer->stream.synchronize());
    report(*renderer);
    // Complete all callbacks while the GLFW runtime is still alive.
    renderer->metrics->wake = {};
    swapchain = {};
    renderer.reset();
    return 0;
}
} // namespace runes::examples::fractal
