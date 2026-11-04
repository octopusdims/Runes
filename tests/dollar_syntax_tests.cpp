#include <runes/dsl/sugar.hpp>
#include <runes/backends/interpreter.hpp>

#include <cstdint>

using namespace runes;

int main() {
    using Pair = Struct<std::uint32_t, std::uint32_t>;
    Callable<Pair(std::uint32_t)> choose = [](UInt value) {
        $if (value == 3u) { $return(make_struct(value, 7u)); };
        $return(make_struct(0u, 0u));
    };
    Callable<std::uint32_t()> literal = [] { $return(5u); };
    Kernel1D kernel = [choose, literal](BufferWrite<std::uint32_t> output) {
        Var<std::uint32_t> value = 0u;
        $for (i, 4u) { value.store(value.load() + i); };
        $if (value.load() < 6u) {
            output.write(def(0u), 1u);
        } $elif (value.load() == 6u) {
            output.write(def(0u), 2u);
        } $else {
            output.write(def(0u), 3u);
        };
        Var<std::uint32_t> repeat = 0u;
        $while (repeat.load() < 3u) {
            repeat.store(repeat.load() + (1u));
            $if (repeat.load() == 2u) { $continue; };
        };
        output.write(def(1u), repeat.load());
        auto pair = choose(repeat.load());
        output.write(def(2u), pair.get<0>() + pair.get<1>() + literal());
    };
    auto device = interpreter::create_device();
    auto output = device.create_buffer<std::uint32_t>(3u);
    auto pipeline = device.compile(kernel);
    if (!pipeline) { return 1; }
    CommandEncoder encoder;
    if (!encoder.dispatch((*pipeline)(output), 1u, 1u)) { return 2; }
    auto submission = device.submit(std::move(encoder));
    if (!submission || !submission->wait()) { return 3; }
    auto result = output.download();
    return result && (*result)[0] == 2u && (*result)[1] == 3u && (*result)[2] == 15u ? 0 : 4;
}
