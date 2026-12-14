// 02_control_flow.cpp
// Device control flow and shader-style value/variable semantics using optional
// DollarSyntax (`$if`, `$for`, `$return`), guarded reads, `if_value`, mutable
// vector lanes, and swizzle writes.
//
// Checked by `runes-lint` to ensure plain `return` is never used inside `$` blocks.

#include <runes/backends/interpreter.hpp>
#include <runes/dsl/sugar.hpp>

#include <algorithm>
#include <array>
#include <iostream>
#include <span>
#include <string_view>

using namespace runes;

int main(int argc, char **argv) {
    const bool dump_ast = argc > 1 && std::string_view{argv[1]} == "--dump";

    // Map signed scalars to RGB colors:
    //   negative -> blue, zero -> green, positive -> red, then scale by `gain`
    //   and accumulate a small loop-driven bias.
    Kernel1D classify = [](BufferRead<float> input, BufferWrite<float3> output, Float gain) {
        const auto i = dispatch_id().x;
        // `$return()` exits only this device lane; plain C++ `return` would
        // abort host recording early.
        $if (i >= output.size()) {
            $return();
        };

        // Guarded read returns 0.f for out-of-range indices without touching memory.
        const auto value = input.read_or(i, 0.f);

        // `if_value` evaluates only the taken branch on the device.
        const auto base = if_value(
            value < 0.f,
            [&] { return dsl::make_float3(0.f, 0.f, -value); },
            [&] { return dsl::make_float3(value, 0.f, 0.f); });

        // `base` is an immutable Value<float3>; `clone` creates a mutable Var<float3>.
        auto color = clone(base);
        $if (value == 0.f) {
            color.g = 1.f;
        };

        // Swap red and blue via `set_swizzle`, then undo with a 2-step loop.
        Var<std::uint32_t> flips = 0u;
        $for (step, 2u) {
            (void)step;
            color.set_swizzle<0, 2>(color.zx());
            flips += 1u;
        };
        const auto total_flips = snapshot(flips);
        $if (total_flips != 2u) {
            color = float3{0.f, 0.f, 0.f};
        };

        color *= gain;
        output.write(i, color);
    };

    auto device = interpreter::create_device();
    const std::array<float, 3> samples{-2.f, 0.f, 1.f};
    auto input = device.create_buffer<float>(std::span{samples});
    if (!input) {
        std::cerr << input.error().describe() << '\n';
        return 1;
    }
    auto output = device.create_buffer<float3>(samples.size());

    auto pipeline = device.compile(classify);
    if (!pipeline) {
        std::cerr << pipeline.error().describe() << '\n';
        return 1;
    }

    CommandEncoder commands;
    // Launch one extra lane (4 > 3) to exercise the `$if (...) { $return(); }` guard.
    if (auto status = commands.dispatch((*pipeline)(*input, output, 0.5f), 4u); !status) {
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

    auto values = output.download();
    const std::array<float3, 3> expected{
        float3{0.f, 0.f, 1.f},
        float3{0.f, 0.5f, 0.f},
        float3{0.5f, 0.f, 0.f},
    };
    if (!values || !std::ranges::equal(*values, expected)) {
        std::cerr << "control-flow output did not match expected colors\n";
        return 1;
    }

    for (const auto &v : *values) {
        std::cout << v.x() << ' ' << v.y() << ' ' << v.z() << '\n';
    }
    if (dump_ast) {
        std::cout << "\n--- AST ---\n" << classify.dump_ast();
    }
}
