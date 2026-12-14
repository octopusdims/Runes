#include <runes/backends/interpreter.hpp>

#include <array>
#include <span>

using namespace runes;

int main() {
    Kernel1D classify = [](BufferRead<std::uint32_t> input,
                           BufferWrite<std::uint32_t> output) {
        const auto i = dispatch_id().x;
        auto value = clone(input.read_or(i, 0u));
        const auto initial = snapshot(value);
        output.write(i, if_value(initial > 3u, [] { return 1u; }, [] { return 0u; }));
    };
    Context context;
    if (!context.register_backend("cpu", interpreter::create_device)) { return 1; }
    auto created = context.create_device("cpu");
    if (!created) { return 1; }
    auto device = std::move(*created);
    const std::array<std::uint32_t, 3> values{2u, 4u, 8u};
    auto input = device.create_buffer<std::uint32_t>(std::span{values});
    if (!input) { return 1; }
    auto output = device.create_buffer<std::uint32_t>(values.size());
    auto pipeline = device.compile(classify);
    if (!pipeline) { return 2; }
    CommandEncoder encoder;
    if (!encoder.dispatch((*pipeline)(*input, output), 3u)) { return 3; }
    auto readback = encoder.download(output);
    if (!readback) { return 4; }
    auto stream = device.create_stream();
    if (!stream) { return 4; }
    auto submission = stream->submit(std::move(encoder));
    if (!submission || !submission->wait()) { return 4; }
    auto profile = submission->profile();
    if (!profile || profile->gpu_ms) { return 6; }
    if (device.capabilities().presentation) { return 7; }
    const auto result = readback->wait();
    return result && *result == std::vector<std::uint32_t>({0u, 1u, 1u}) ? 0 : 5;
}
