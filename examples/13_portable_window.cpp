// 13_portable_window.cpp
// Portable real-time compute presentation using `Runes::GUI` (`runes::Window`)
// and `Swapchain` with zero platform-specific Win32, X11, Wayland, or AppKit code.
//
// Usage: runes-portable-window [--backend vulkan|metal|cpu] [--frames N]

#include "common/example_helpers.hpp"
#include <runes/gui/window.hpp>

#include <charconv>
#include <chrono>
#include <cstdint>
#include <iostream>

using namespace runes;
using namespace runes::examples;

int main(int argc, char **argv) {
    return run_example([&] {
        const auto backend = parse_backend_arg(argc, argv, default_compute_backend());
        std::uint32_t max_frames = 0u;
        if (auto frames_arg = parse_value_arg(argc, argv, "--frames")) {
            auto parsed = std::from_chars(frames_arg->data(), frames_arg->data() + frames_arg->size(), max_frames);
            check(parsed.ec == std::errc{} && parsed.ptr == frames_arg->data() + frames_arg->size(),
                  "invalid --frames count");
        }

        auto device = create_device_or_skip(backend, /*include_interpreter=*/false);
        if (!device.capabilities().presentation) {
            throw BackendUnavailable{"selected backend does not support swapchain presentation"};
        }

        Window window{{.title = "Runes Portable Window (" + device.name() + ")",
                       .size = {640, 480},
                       .resizable = true}};
        auto fb = window.framebuffer_size();
        auto swapchain = require(device.create_swapchain(
            window.surface(), {.width = fb.width, .height = fb.height, .vsync = true}));
        auto frame = device.create_texture2d<float4>(fb.width, fb.height);

        Kernel2D wave = [](TextureWrite<float4> out, Float time) {
            set_block_size(8, 8);
            const auto p = dispatch_id().xy();
            const auto extent = out.size();
            if_(all(p.x < extent.x, p.y < extent.y), [&] {
                const auto u = (cast<float>(p.x) + 0.5f) / cast<float>(extent.x);
                const auto v = (cast<float>(p.y) + 0.5f) / cast<float>(extent.y);
                const auto r = 0.5f + 0.5f * sin(u * 6.283185f + time);
                const auto g = 0.5f + 0.5f * cos(v * 6.283185f - time * 0.7f);
                const auto b = 0.5f + 0.5f * sin((u + v) * 3.141593f + time * 0.5f);
                out.write(p, dsl::make_float4(r, g, b, 1.f));
            });
        };
        auto shader = require(device.compile(wave));

        const auto start = std::chrono::steady_clock::now();
        std::uint32_t rendered = 0u;

        while (!window.should_close() && (max_frames == 0u || rendered < max_frames)) {
            Window::poll_events();
            if (window.key_pressed(WindowKey::escape)) {
                window.request_close();
                break;
            }
            const auto current = window.framebuffer_size();
            if (current.width == 0u || current.height == 0u) {
                continue;
            }
            if (current.width != frame.width() || current.height != frame.height()) {
                require(swapchain.resize(current.width, current.height));
                frame = device.create_texture2d<float4>(current.width, current.height);
            }

            const float elapsed = std::chrono::duration<float>(
                std::chrono::steady_clock::now() - start).count();
            CommandEncoder commands;
            require(commands.dispatch(shader(frame, elapsed),
                                      DispatchSize::two(frame.width(), frame.height())));
            if (!require(commands.present(swapchain, frame))) {
                continue;
            }
            require(require(device.submit(std::move(commands))).wait());
            ++rendered;
        }
        std::cout << device.name() << ": presented " << rendered << " frames via Runes::GUI\n";
    });
}
