#include <runes/dsl/sugar.hpp>
#include <runes/backends/interpreter.hpp>

#include <array>
#include <span>

using namespace runes;

int main() {
    Kernel1D double_values = [](BufferRead<float> input,
                                BufferWrite<float> output) {
        auto i = dispatch_id().x;
        output.write(i, input.read(i) * 2.0f);
    };
    auto device = interpreter::create_device();
    const std::array<float, 2> values{3.0f, 7.0f};
    auto input = device.create_buffer<float>(std::span{values});
    if (!input) { return 1; }
    auto output = device.create_buffer<float>(2u);
    auto pipeline = device.compile(double_values);
    if (!pipeline) { return 2; }
    CommandEncoder encoder;
    if (!encoder.dispatch((*pipeline)(*input, output), 2u, 2u)) { return 3; }
    auto submission = device.submit(std::move(encoder));
    if (!submission) { return 4; }
    if (!submission->wait()) { return 5; }
    auto result = output.download();
    return result && (*result)[0] == 6.0f && (*result)[1] == 14.0f ? 0 : 6;
}

