// 01_hello_compute.cpp
// Self-contained first Runes compute program: record a 1D kernel with a typed
// scalar parameter, compile it for any available backend, and verify output.
//
// Usage: runes-hello-compute [--backend interpreter|cpu|vulkan|metal] [--dump]

#include <runes/backends/interpreter.hpp>
#include <runes/runtime/context.hpp>
#ifdef RUNES_EXAMPLE_CPU
#include <runes/backends/cpu.hpp>
#endif
#ifdef RUNES_EXAMPLE_METAL
#include <runes/backends/metal.hpp>
#endif
#ifdef RUNES_EXAMPLE_VULKAN
#include <runes/backends/vulkan.hpp>
#endif

#include <array>
#include <cmath>
#include <iostream>
#include <span>
#include <string_view>

using namespace runes;

int main(int argc, char **argv) {
    std::string_view backend = "interpreter";
    bool dump = false;
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg = argv[i];
        if (arg == "--dump") {
            dump = true;
        } else if (arg == "--backend" && i + 1 < argc) {
            backend = argv[++i];
        } else if (!arg.starts_with('-')) {
            backend = arg;
        }
    }

    // Recording happens once on the host. `if_` emits device control flow;
    // `scale` is a per-dispatch value argument (no uniform buffer needed).
    Kernel1D saxpy = [](BufferRead<float> x, BufferRead<float> y, BufferWrite<float> out,
                        Float scale) {
        set_block_size(64);
        const auto i = dispatch_id().x;
        if_(i < out.size(), [&] {
            out.write(i, x.read(i) * scale + y.read(i));
        });
    };

    Context context;
    (void)context.register_backend("interpreter", [] {
        return std::expected<Device, Error>{interpreter::create_device()};
    });
#ifdef RUNES_EXAMPLE_CPU
    (void)context.register_backend("cpu", [] { return cpu::create_device(); });
#endif
#ifdef RUNES_EXAMPLE_METAL
    (void)context.register_backend("metal", [] { return metal::create_device(); });
#endif
#ifdef RUNES_EXAMPLE_VULKAN
    (void)context.register_backend("vulkan", [] { return vulkan::create_device(); });
#endif

    auto device_result = context.create_device(backend);
    if (!device_result) {
        std::cerr << device_result.error().describe() << '\n';
        return device_result.error().code == ErrorCode::backend_unavailable ? 77 : 1;
    }
    auto device = std::move(*device_result);

    const std::array<float, 4> x_host{1.f, 2.f, 3.f, 4.f};
    const std::array<float, 4> y_host{10.f, 20.f, 30.f, 40.f};
    auto x = device.create_buffer<float>(std::span{x_host});
    auto y = device.create_buffer<float>(std::span{y_host});
    if (!x || !y) {
        std::cerr << "buffer upload failed\n";
        return 1;
    }
    auto out = device.create_buffer<float>(x_host.size());

    auto compiled = device.compile(saxpy);
    if (!compiled) {
        std::cerr << compiled.error().describe() << '\n';
        return 1;
    }
    // `Shader1D<...>` names the compiled pipeline type cleanly.
    const Shader1D<BufferRead<float>, BufferRead<float>, BufferWrite<float>, Float> shader =
        std::move(*compiled);

    CommandEncoder commands;
    if (auto status = commands.dispatch(shader(*x, *y, out, 2.5f), 4u); !status) {
        std::cerr << status.error().describe() << '\n';
        return 1;
    }
    auto submission = device.submit(std::move(commands));
    if (!submission) {
        std::cerr << submission.error().describe() << '\n';
        return 1;
    }
    if (auto done = submission->wait(); !done) {
        std::cerr << done.error().describe() << '\n';
        return 1;
    }

    auto result = out.download();
    if (!result) {
        std::cerr << result.error().describe() << '\n';
        return 1;
    }

    const std::array<float, 4> expected{12.5f, 25.f, 37.5f, 50.f};
    for (std::size_t i = 0; i < expected.size(); ++i) {
        if (std::abs((*result)[i] - expected[i]) > 1e-5f) {
            std::cerr << "mismatch at " << i << ": got " << (*result)[i] << '\n';
            return 1;
        }
    }

    std::cout << device.name() << ":";
    for (float v : *result) {
        std::cout << ' ' << v;
    }
    std::cout << '\n';

    if (dump) {
        std::cout << "\n--- AST ---\n" << saxpy.dump_ast();
        if (!shader.generated_source().empty()) {
            std::cout << "\n--- generated source ---\n" << shader.generated_source();
        }
    }
}
