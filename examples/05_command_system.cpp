#include <runes/backends/interpreter.hpp>

#include <array>
#include <cstdint>
#include <iostream>
#include <span>

using namespace runes;

int main() {
    Kernel1D increment = [](BufferRead<std::uint32_t> input,
                            BufferWrite<std::uint32_t> output) {
        output.write(dispatch_id().x, input.read(dispatch_id().x) + 1u);
    };
    auto device = interpreter::create_device();
    const std::array<std::uint32_t, 4> source_values{1u, 2u, 3u, 4u};
    auto source = device.create_buffer<std::uint32_t>(std::span{source_values});
    if (!source) { return 1; }
    auto staging = device.create_buffer<std::uint32_t>(4u);
    auto output = device.create_buffer<std::uint32_t>(4u);
    auto pipeline = device.compile(increment);
    if (!pipeline) { return 1; }

    CommandEncoder encoder;
    if (!encoder.copy(*source, staging, 4u)) { return 1; }
    if (!encoder.dispatch((*pipeline)(staging, output), 4u, 4u)) { return 1; }
    std::cout << "tracked dependencies: " << encoder.dependency_count() << '\n';

    auto submission = device.submit(std::move(encoder));
    if (!submission) { return 1; }
    std::cout << "CPU work can continue before wait()\n";
    if (auto result = submission->wait(); !result) { return 1; }
    auto values = output.download();
    if (!values) { return 1; }
    for (auto value : *values) { std::cout << value << ' '; }
    std::cout << '\n';
}
