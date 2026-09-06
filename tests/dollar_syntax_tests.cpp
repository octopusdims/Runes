#include <runes/dsl/sugar.hpp>
#include <runes/interpreter.hpp>

#include <cstdint>

using namespace runes;

int main() {
    Kernel1D kernel = [](BufferWrite<std::uint32_t> output) {
        UInt value = 0u;
        $for (i, 4u) { value += i; };
        $if (value < 6u) {
            output.write(def(0u), 1u);
        } $elif (value == 6u) {
            output.write(def(0u), 2u);
        } $else {
            output.write(def(0u), 3u);
        };
    };
    auto device = interpreter::create_device();
    auto output = device.create_buffer<std::uint32_t>(1u);
    auto pipeline = device.compile(kernel);
    if (!pipeline) { return 1; }
    CommandEncoder encoder;
    if (!encoder.dispatch((*pipeline)(output), 1u, 1u)) { return 2; }
    auto submission = device.submit(std::move(encoder));
    if (!submission || !submission->wait()) { return 3; }
    auto result = output.download();
    return result && (*result)[0] == 2u ? 0 : 4;
}
