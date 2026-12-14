#include <runes/backends/interpreter.hpp>
#include <runes/debug.hpp>
#include <iostream>

using namespace runes;

template <typename T> T require(std::expected<T, Error> result) {
    if (!result) throw std::runtime_error{result.error().describe()};
    if constexpr (!std::is_void_v<T>) return std::move(*result);
}

int main(int argc, char **argv) try {
    DebugOptions debug{.ast = true, .ir_before = true, .ir_after = true,
                       .msl = debug_msl_available(), .spirv = debug_spirv_available(),
                       .timings = true, .regions = true, .trace_id = DispatchSize{1, 0, 0},
                       .print_capacity = 3};
    auto trace = debug.make_trace();
    auto device = interpreter::create_debug_device(trace);
    DebugPrintBuffer log{device, debug};
    Kernel1D classify = [log](BufferRead<float> input, BufferWrite<float> output) {
        const auto i = dispatch_id().x;
        record_region("amplitude", [&] {
            Var v = input.read(i);
            if_(v < 0.f, [&] { v.store(-v); });
            output.write(i, v);
            debug_print(log, v);
        });
    };
    const std::filesystem::path directory = argc > 1 ? argv[1] : "runes-debug-output";
    auto pipeline = require(compile_debug(device, classify, directory, debug));
    auto input = require(device.create_buffer<float>(std::array{1.f, -2.f, 3.f, -4.f}));
    auto output = device.create_buffer<float>(4u);
    CommandEncoder encoder;
    require(encoder.dispatch(pipeline(input, output), 4u));
    require(require(device.submit(std::move(encoder))).wait());
    std::cout << "Artifacts in " << directory << '\n' << trace->format() << require(log.read()).format();
    return require(output.download()) == std::vector{1.f, 2.f, 3.f, 4.f} ? 0 : 1;
} catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
}
