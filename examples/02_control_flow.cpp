#include <runes/dsl/sugar.hpp>
#include <runes/backends/interpreter.hpp>

#include <algorithm>
#include <array>
#include <iostream>
#include <span>

using namespace runes;

int main() {
    Kernel1D classify = [](BufferRead<float> input, BufferWrite<float3> output, Float gain) {
        const auto i = dispatch_id().x;
        // Both size checks are safe for every lane. Only valid lanes read input.
        $if (!all(i < input.size(), i < output.size())) { $return(); };

        const auto value = input.read(i);
        Var color = Float3{0.f};
        $if (value < 0.f) {
            color.b = -value;
        } $elif (value > 0.f) {
            color.r = value;
        } $else {
            color.g = 1.f;
        };
        color *= gain;
        output.write(i, color);
    };

    auto device = interpreter::create_device();
    const std::array samples{-2.f, 0.f, 1.f};
    auto input = device.create_buffer<float>(std::span{samples});
    if (!input) return 1;
    auto output = device.create_buffer<float3>(samples.size());
    auto pipeline = device.compile(classify);
    if (!pipeline) {
        std::cerr << pipeline.error().describe() << '\n';
        return 1;
    }
    CommandEncoder encoder;
    // Launch one extra lane to exercise the guard.
    if (auto result = encoder.dispatch((*pipeline)(*input, output, 0.5f), 4u); !result) {
        std::cerr << result.error().describe() << '\n';
        return 1;
    }
    auto submission = device.submit(std::move(encoder));
    if (!submission) { return 1; }
    if (auto result = submission->wait(); !result) { return 1; }
    auto values = output.download();
    const std::array expected{float3{0, 0, 1}, float3{0, .5f, 0}, float3{.5f, 0, 0}};
    if (!values || !std::ranges::equal(*values, expected)) return 1;
    for (const auto &v : *values) std::cout << v.x() << ' ' << v.y() << ' ' << v.z() << '\n';
    std::cout << "\n\n" << classify.dump_ast();
}

