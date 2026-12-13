#include <runes/backends/metal.hpp>

#include <array>
#include <iostream>
#include <span>

using namespace runes;

int main() {
    Kernel1D add = [](BufferRead<float> a, BufferRead<float> b,
                      BufferWrite<float> output) {
        const auto i = dispatch_id().x;
        if_(all(i < a.size(), i < b.size(), i < output.size()), [&] {
            output.write(i, a.read(i) + b.read(i));
        });
    };
    auto device_result = metal::create_device();
    if (!device_result) {
        std::cerr << device_result.error().describe() << '\n';
        return 1;
    }
    auto device = std::move(*device_result);
    const std::array<float, 4> av{1, 2, 3, 4};
    const std::array<float, 4> bv{10, 20, 30, 40};
    auto a = device.create_buffer<float>(std::span{av});
    auto b = device.create_buffer<float>(std::span{bv});
    auto output = device.create_buffer<float>(4u);
    auto pipeline = device.compile(add);
    if (!a || !b || !pipeline) { return 1; }
    CommandEncoder encoder;
    if (!encoder.dispatch((*pipeline)(*a, *b, output), 4u)) { return 1; }
    auto submission = device.submit(std::move(encoder));
    if (!submission) { return 1; }
    if (auto result = submission->wait(); !result) {
        std::cerr << result.error().describe() << '\n';
        return 1;
    }
    auto result = output.download();
    if (!result) { return 1; }
    std::cout << device.name() << ':';
    for (auto value : *result) { std::cout << ' ' << value; }
    std::cout << "\n\n--- runtime-compiled MSL ---\n"
              << pipeline->generated_source();
}
