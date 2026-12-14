// 12_debug.cpp
// Self-contained Runes::Debug walkthrough: export AST/IR/backend artifacts with
// `compile_debug`, mark recording regions with `record_region`, trace a single
// lane on the debug interpreter, and print device values via `DebugPrintBuffer`.
//
// Also built directly as an external `find_package(Runes)` consumer test.
// Usage: runes-debug [output-directory]

#include <runes/backends/interpreter.hpp>
#include <runes/debug.hpp>

#include <array>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <vector>

using namespace runes;

namespace {
template <typename T> T require(std::expected<T, Error> result) {
    if (!result) {
        throw std::runtime_error{result.error().describe()};
    }
    if constexpr (!std::is_void_v<T>) {
        return std::move(*result);
    }
}
} // namespace

int main(int argc, char **argv) try {
    DebugOptions options{
        .ast = true,
        .ir_before = true,
        .ir_after = true,
        .msl = debug_msl_available(),
        .spirv = debug_spirv_available(),
        .timings = true,
        .regions = true,
        .trace_id = DispatchSize{1, 0, 0}, // Trace lane 1 during interpreter execution.
        .print_capacity = 3,
    };

    auto trace = options.make_trace();
    auto device = interpreter::create_debug_device(trace);
    DebugPrintBuffer log{device, options};

    Kernel1D abs_values = [log](BufferRead<float> input, BufferWrite<float> output) {
        const auto i = dispatch_id().x;
        // Named regions appear in exported compilation timings without changing program identity.
        record_region("amplitude", [&] {
            Var v = input.read(i);
            if_(v < 0.f, [&] { v.store(-v); });
            output.write(i, v);
            debug_print(log, v);
        });
    };

    const std::filesystem::path directory = argc > 1 ? argv[1] : "runes-debug-output";
    auto pipeline = require(compile_debug(device, abs_values, directory, options));

    auto input = require(device.create_buffer<float>(std::array{1.f, -2.f, 3.f, -4.f}));
    auto output = device.create_buffer<float>(4u);

    CommandEncoder commands;
    require(commands.dispatch(pipeline(input, output), 4u));
    require(require(device.submit(std::move(commands))).wait());

    std::cout << "Artifacts in " << directory << '\n'
              << trace->format()
              << require(log.read()).format();

    const auto values = require(output.download());
    return values == std::vector{1.f, 2.f, 3.f, 4.f} ? 0 : 1;
} catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
}
