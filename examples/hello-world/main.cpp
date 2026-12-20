// Minimal single-source Runes compute kernel: add two buffers on any backend.
// Usage: runes-hello-world [--backend interpreter|cpu|vulkan|metal] [--dump]

#include "common/example_helpers.hpp"

#include <array>
#include <iostream>
#include <span>

using namespace runes;
using namespace runes::examples;

int main(int argc, char **argv) {
    return run_example([&] {
        const auto backend = parse_backend_arg(argc, argv, default_compute_backend());
        const bool dump = has_flag(argc, argv, "--dump");

        Kernel1D add = [](BufferRead<float> a, BufferRead<float> b, BufferWrite<float> out) {
            set_block_size(64);
            const auto i = dispatch_id().x;
            if_(i < out.size(), [&] {
                out.write(i, a.read(i) + b.read(i));
            });
        };

        auto device = create_device_or_skip(backend);
        const std::array<float, 8> a_host{1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f, 8.f};
        const std::array<float, 8> b_host{10.f, 20.f, 30.f, 40.f, 50.f, 60.f, 70.f, 80.f};

        auto a = require(device.create_buffer<float>(std::span{a_host}));
        auto b = require(device.create_buffer<float>(std::span{b_host}));
        auto out = device.create_buffer<float>(a_host.size());
        auto shader = require(device.compile(add));

        CommandEncoder commands;
        require(commands.dispatch(shader(a, b, out), static_cast<std::uint32_t>(a_host.size())));
        require(require(device.submit(std::move(commands))).wait());

        const auto result = require(out.download());
        std::cout << device.name() << ":";
        for (std::size_t i = 0; i < result.size(); ++i) {
            check_near(result[i], a_host[i] + b_host[i], 1e-5f, "add");
            std::cout << ' ' << result[i];
        }
        std::cout << '\n';

        if (dump) {
            std::cout << "\n--- AST ---\n" << add.dump_ast();
            if (!shader.generated_source().empty()) {
                std::cout << "\n--- Generated source ---\n" << shader.generated_source();
            }
        }
    });
}
