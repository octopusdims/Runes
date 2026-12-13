#include <runes/backends/interpreter.hpp>

#include <array>
#include <cstdint>
#include <iostream>
#include <span>

using namespace runes;

int main() {
    Kernel1D histogram = [](BufferRead<std::uint32_t> input,
                            BufferReadWrite<std::uint32_t> bins) {
        set_block_size(4);
        ThreadgroupArray<std::uint32_t, 4> staged;
        staged.write(thread_id().x, input.read(dispatch_id().x));
        threadgroup_barrier();
        (void)bins.atomic_fetch_add(staged.read(thread_id().x), 1u);
    };

    auto device = interpreter::create_device();
    const std::array<std::uint32_t, 8> input_values{0u, 1u, 1u, 3u,
                                                    0u, 2u, 3u, 1u};
    auto input = device.create_buffer<std::uint32_t>(std::span{input_values});
    if (!input) { return 1; }
    auto bins = device.create_buffer<std::uint32_t>(4u);
    auto pipeline = device.compile(histogram);
    if (!pipeline) { return 1; }
    CommandEncoder encoder;
    if (!encoder.dispatch((*pipeline)(*input, bins), 8u)) { return 1; }
    auto submission = device.submit(std::move(encoder));
    if (!submission) { return 1; }
    if (auto result = submission->wait(); !result) { return 1; }
    auto result = bins.download();
    if (!result) { return 1; }
    std::cout << "histogram:";
    for (auto value : *result) { std::cout << ' ' << value; }
    std::cout << "\n\n" << histogram.dump_ast();
}
