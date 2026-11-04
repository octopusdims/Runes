#include "../common/backend_device.hpp"
#include "../../examples/platform/glfw_window.hpp"
#include <iostream>

using namespace runes;
template <class T> T require(std::expected<T, Error> r) {
    if (!r)
        throw std::runtime_error{r.error().describe() + '\n' + r.error().generated_source};
    return std::move(*r);
}
void require(std::expected<void, Error> r) {
    if (!r)
        throw std::runtime_error{r.error().describe()};
}
int main(int argc, char **argv) {
    try {
        auto selected = tests::create_device("--vulkan");
        if (!selected) {
            std::cerr << selected.error().describe() << '\n';
            return selected.error().code == ErrorCode::backend_unavailable ? 77 : 1;
        }
        auto device = std::move(*selected);
        examples::GlfwWindow window{160, 120, "Runes Vulkan presentation test", argc > 1 ? argv[1] : ""};
        auto chain = require(device.create_swapchain(window.surface(), {.width = 160, .height = 120}));
        auto stream = require(device.create_stream());
        auto image = device.create_texture2d<float4>(17, 19);
        std::vector<float4> pixels(17 * 19, float4{.2f, .6f, .9f, 1});
        require(image.upload(pixels));
        unsigned presented = 0, discarded = 0;
        auto until = std::chrono::steady_clock::now() + std::chrono::seconds(15);
        for (unsigned i = 0; i < 80 && std::chrono::steady_clock::now() < until;) {
            glfwPollEvents();
            CommandEncoder commands;
            if (!require(commands.present(chain, image))) {
                glfwWaitEventsTimeout(.001);
                continue;
            }
            if (i % 5 == 0)
                ++discarded; // Return the acquired image for reuse without submitting.
            else {
                require(require(stream.submit(std::move(commands))).wait());
                ++presented;
            }
            ++i;
            if (i == 20 || i == 40) {
                // Keep an acquired, unsubmitted image alive across swapchain recreation.
                CommandEncoder old;
                const bool retained = require(old.present(chain, image));
                glfwSetWindowSize(window.get(), 180 + i, 140 + i);
                glfwPollEvents();
                int width{}, height{};
                glfwGetFramebufferSize(window.get(), &width, &height);
                if (width && height)
                    require(chain.resize(width, height));
                require(chain.set_vsync(i == 20));
                if (retained)
                    require(require(stream.submit(std::move(old))).wait());
            }
            if (i == 60) {
                glfwIconifyWindow(window.get());
                glfwPollEvents();
                CommandEncoder minimized;
                (void)require(minimized.present(chain, image));
                glfwRestoreWindow(window.get());
                glfwPollEvents();
            }
        }
        require(stream.synchronize());
        chain = {};
        glfwSetWindowShouldClose(window.get(), GLFW_TRUE);
        if (presented < 40 || discarded < 10)
            throw std::runtime_error{"insufficient actual presentations"};
        std::cout << "Presented " << presented << " frames; safely discarded " << discarded
                  << "; resize, VSync and window shutdown passed\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
