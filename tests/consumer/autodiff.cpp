#include <runes/autodiff.hpp>
#include <runes/backends/interpreter.hpp>

#include <array>
#include <iostream>
#include <span>
#include <vector>

using namespace runes;

int main() {
    dsl::Callable<float(float)> square = [](dsl::Float x) { return x * x; };
    const ad::TransformOptions options{.primal_storage = ad::PrimalStorage::recompute_bounded};
    auto jvp = ad::jvp(square, options);
    auto vjp = ad::vjp(square, options);
    auto grad = ad::grad(square, options);
    if (!jvp || !vjp || !grad) {
        std::cerr << (!jvp ? jvp.error().describe() :
                      !vjp ? vjp.error().describe() : grad.error().describe()) << '\n';
        return 1;
    }
    Kernel1D differentiate = [j = *jvp, v = *vjp, g = *grad](BufferWrite<float> output) {
        const auto forward = j(3.0f, 2.0f);
        const auto reverse = v(3.0f, -3.0f);
        const auto gradient = g(3.0f);
        output.write(0u, forward.get<0>());
        output.write(1u, forward.get<1>());
        output.write(2u, reverse.get<0>());
        output.write(3u, reverse.get<1>());
        output.write(4u, gradient.get<0>());
    };
    auto device = interpreter::create_device();
    auto output = device.create_buffer<float>(5u);
    auto pipeline = device.compile(differentiate);
    if (!pipeline) { std::cerr << pipeline.error().describe() << '\n'; return 2; }
    CommandEncoder encoder;
    if (auto recorded = encoder.dispatch((*pipeline)(output), 1u, 1u); !recorded) {
        std::cerr << recorded.error().describe() << '\n'; return 3;
    }
    auto readback = encoder.download(output);
    if (!readback) { return 4; }
    auto submission = device.submit(std::move(encoder));
    if (!submission || !submission->wait()) { return 5; }
    const auto result = readback->wait();
    if (!result || *result != std::vector<float>{9.f, 12.f, 9.f, -18.f, 6.f}) { return 6; }
    return 0;
}
