#include <runes/backends/metal.hpp>

using namespace runes;

int main() {
    auto device = metal::create_device();
    if (!device) { return 77; }
    auto buffer = device->create_buffer<std::uint32_t>(1);
    Kernel1D fill = [](BufferWrite<std::uint32_t> out) { out.write(def(0u), 5u); };
    auto pipeline = device->compile(fill);
    if (!pipeline) { return 1; }
    CommandEncoder commands;
    if (!commands.dispatch((*pipeline)(buffer), 1, 1)) { return 2; }
    auto result = commands.download(buffer);
    if (!result) { return 3; }
    auto submitted = device->submit(std::move(commands));
    if (!submitted) { return 4; }
    auto profile = submitted->profile();
    if (!profile || !profile->gpu_ms || *profile->gpu_ms <= 0) { return 6; }
    bool notified = false;
    if (!submitted->on_complete([&](auto status) { notified = status.has_value(); }) || !notified) { return 7; }
    auto values = result->wait();
    return values && (*values)[0] == 5 ? 0 : 5;
}
