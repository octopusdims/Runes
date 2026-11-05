#include <runes/dsl/sugar.hpp>
#include <runes/backends/interpreter.hpp>

#include <cstdint>
#include <iostream>

using namespace runes;

int main() {
    Kernel1D classify = [](BufferWrite<std::uint32_t> output) {
        UInt value = dispatch_id().x;
        $if (value < 3u) {
            output.write(value, 10u);
        } $elif (value < 6u) {
            output.write(value, 20u);
        } $else {
            output.write(value, 30u);
        };
    };

    auto device = interpreter::create_device();
    auto output = device.create_buffer<std::uint32_t>(8u);
    auto pipeline = device.compile(classify);
    if (!pipeline) {
        std::cerr << pipeline.error().describe() << '\n';
        return 1;
    }
    CommandEncoder encoder;
    if (auto result = encoder.dispatch((*pipeline)(output), 8u); !result) {
        std::cerr << result.error().describe() << '\n';
        return 1;
    }
    auto submission = device.submit(std::move(encoder));
    if (!submission) { return 1; }
    if (auto result = submission->wait(); !result) { return 1; }
    auto values = output.download();
    if (!values) { return 1; }
    for (auto value : *values) { std::cout << value << ' '; }
    std::cout << "\n\n" << classify.dump_ast();
}

