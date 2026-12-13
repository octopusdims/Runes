#include <runes/dsl/sugar.hpp>
#include <runes/backends/interpreter.hpp>

#include <array>
#include <cstdint>

using namespace runes;

int main() {
    using Pair = Struct<std::uint32_t, std::uint32_t>;
    Callable<Pair(std::uint32_t)> choose = [](UInt value) {
        $if (value == 3u) { $return(make_struct(value, 7u)); };
        $return(make_struct(0u, 0u));
    };
    Callable<std::uint32_t()> literal = [] { $return(5u); };
    Kernel1D kernel = [choose, literal](BufferRead<std::uint32_t> input, BufferWrite<std::uint32_t> output) {
        Var value = 0u;
        $for (i, 4u) { value += i; };
        Var enabled = value == 6u;
        $if (value < 6u) {
            output.write(def(0u), 1u);
        } $elif (enabled) {
            output.write(def(0u), 2u);
        } $else {
            output.write(def(0u), 3u);
        };
        Var repeat = 0u;
        $while (enabled) {
            repeat += 1u;
            $if (repeat > 3u) { $break; }; // Detect a stale loop predicate without hanging.
            $if (repeat == 2u) { $continue; };
            enabled = repeat < 3u;
        };
        output.write(1u, repeat);
        auto pair = choose(repeat);
        output.write(2u, pair.get<0>() + pair.get<1>() + literal());

        // The second iteration must skip the out-of-range read entirely.
        Var sum = 0u;
        $for (i, 2u) {
            $if (i < 1u) {
                const auto x = input.read(i);
                $if (all(x > 0u, x < 10u)) { sum += x; };
            };
        };
        output.write(3u, sum);
    };
    auto device = interpreter::create_device();
    auto input = device.create_buffer<std::uint32_t>(std::array{7u});
    if (!input) { return 1; }
    auto output = device.create_buffer<std::uint32_t>(4u);
    auto pipeline = device.compile(kernel);
    if (!pipeline) { return 1; }
    CommandEncoder encoder;
    if (!encoder.dispatch((*pipeline)(*input, output), 1u)) { return 2; }
    auto submission = device.submit(std::move(encoder));
    if (!submission || !submission->wait()) { return 3; }
    auto result = output.download();
    return result && (*result)[0] == 2u && (*result)[1] == 3u && (*result)[2] == 15u && (*result)[3] == 7u ? 0 : 4;
}
