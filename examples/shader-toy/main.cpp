// Real-time procedural shader presented in a portable Runes::GUI window
// with zero platform-specific Win32, X11, Wayland, or AppKit code.
// Usage: runes-shader-toy [--backend vulkan|metal|cpu] [--frames N]

#include "common/sequence.hpp"
#include <runes/gui/window.hpp>
#include <runes/math.hpp>

#include <chrono>
#include <cstdint>
#include <iostream>

using namespace runes;
using namespace runes::examples;

int main(int argc, char **argv) {
    return run_example([&] {
        const auto backend = parse_backend_arg(argc, argv, default_compute_backend());
        const auto max_frames = parse_value_arg(argc, argv, "--frames")
            ? parse_uint_arg(argc, argv, "--frames", 1u, 100000u)
            : 0u;

        auto device = create_device_or_skip(backend, /*include_interpreter=*/false);
        if (!device.capabilities().presentation) {
            throw BackendUnavailable{"selected backend does not support swapchain presentation"};
        }

        Window window{{.title = "Runes Shader Toy (" + device.name() + ")",
                       .size = {800, 500},
                       .resizable = true}};
        auto fb = window.framebuffer_size();
        auto swapchain = require(device.create_swapchain(
            window.surface(), {.width = fb.width, .height = fb.height, .vsync = true}));
        auto frame = device.create_texture2d<float4>(fb.width, fb.height);

        Kernel2D shader_toy = [](TextureWrite<float4> out, Float time) {
            set_block_size(8, 8);
            const auto p = dispatch_id().xy();
            const auto extent = out.size();
            if_(all(p.x < extent.x, p.y < extent.y), [&] {
                const auto aspect = cast<float>(extent.x) / cast<float>(extent.y);
                const auto x = ((cast<float>(p.x) + 0.5f) / cast<float>(extent.x) * 2.f - 1.f) * aspect;
                const auto y = 1.f - (cast<float>(p.y) + 0.5f) / cast<float>(extent.y) * 2.f;

                const auto qx = x + 0.35f * sin(2.2f * y + time * 0.8f);
                const auto qy = y + 0.35f * cos(2.2f * x - time * 0.6f);
                const auto r = length(dsl::make_float2(qx, qy));
                const auto wave = 0.5f + 0.5f * sin(7.f * r - time * 1.8f + 2.f * sin(3.f * qx - 2.f * qy));
                const auto glow = exp(-1.2f * r * r);

                const auto slate = dsl::make_float3(0.05f, 0.08f, 0.13f);
                const auto teal = dsl::make_float3(0.11f, 0.48f, 0.56f);
                const auto amber = dsl::make_float3(0.96f, 0.45f, 0.18f);
                const auto col = lerp(lerp(slate, teal, wave), amber, pow(wave, 5.f) * (0.45f + 0.55f * glow));
                out.write(p, dsl::make_float4(col.x, col.y, col.z, 1.f));
            });
        };
        auto shader = require(device.compile(shader_toy));

        const auto start = std::chrono::steady_clock::now();
        std::uint32_t rendered = 0u;

        while (!window.should_close() && (max_frames == 0u || rendered < max_frames)) {
            Window::poll_events();
            if (window.key_pressed(WindowKey::escape)) {
                window.request_close();
                break;
            }
            const auto current = window.framebuffer_size();
            if (current.width == 0u || current.height == 0u) continue;
            if (current.width != frame.width() || current.height != frame.height()) {
                require(swapchain.resize(current.width, current.height));
                frame = device.create_texture2d<float4>(current.width, current.height);
            }
            const float elapsed = std::chrono::duration<float>(
                std::chrono::steady_clock::now() - start).count();
            CommandEncoder commands;
            require(commands.dispatch(shader(frame, elapsed),
                                      DispatchSize::two(frame.width(), frame.height())));
            if (!require(commands.present(swapchain, frame))) continue;
            require(require(device.submit(std::move(commands))).wait());
            ++rendered;
        }
        std::cout << device.name() << ": presented " << rendered << " frames\n";
    });
}
