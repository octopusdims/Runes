#include <runes/gui/window.hpp>
#ifdef RUNES_GUI_Metal
#include <runes/backends/metal.hpp>
#elif defined(RUNES_GUI_CPU)
#include <runes/backends/cpu.hpp>
#else
#include <runes/backends/vulkan.hpp>
#endif
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <thread>

template <typename T> T checked(std::expected<T, runes::Error> result) {
    if (!result) throw std::runtime_error(result.error().describe());
    if constexpr (!std::is_void_v<T>) return std::move(*result);
}

int main() {
    try {
        using namespace runes;
        Window window{{.title = "Installed Runes presentation", .size = {96, 64}}};
#ifdef RUNES_GUI_Metal
        auto device = checked(metal::create_device());
#elif defined(RUNES_GUI_CPU)
        auto device = checked(cpu::create_device({.worker_threads = 2}));
#else
        auto device = checked(vulkan::create_device({.validation = std::getenv("RUNES_VULKAN_VALIDATION") != nullptr}));
#endif
        auto stream = checked(device.create_stream());
        auto swapchain = checked(device.create_swapchain(window.surface(), {.width = 96, .height = 64}));
        Window::poll_events(); // Paint the initial CPU frame before acquiring on Wayland.
        auto image = device.create_texture2d<float4>(16, 16);
        std::vector<float4> pixels(256, float4{0.2f, 0.4f, 0.8f, 1.f});
        auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(8);
        unsigned frames = 0;
        while (frames != 3 && std::chrono::steady_clock::now() < deadline) {
            Window::poll_events();
            auto size = window.framebuffer_size();
            if (size.width && size.height) {
                if (swapchain.options().width != size.width || swapchain.options().height != size.height)
                    checked(swapchain.resize(size.width, size.height));
                CommandEncoder commands;
                checked(commands.upload(image, std::span<const float4>{pixels}));
                if (checked(commands.present(swapchain, image))) {
                    checked(checked(stream.submit(std::move(commands))).wait());
                    if (++frames == 1) window.resize({173, 91});
                }
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        if (frames != 3) throw std::runtime_error("installed Window/backend did not present three frames");
        window.request_close();
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
