#include <iostream>
#include <runes/compute.hpp>
#include <runes/backends/cpu.hpp>

int main() {
    using namespace runes;
    auto device = cpu::create_device({.worker_threads = 2});
    if (!device) {
        std::cerr << device.error().describe();
        return 1;
    }
    Kernel1D kernel = [](BufferWrite<float> out) { out.write(dispatch_id().x, 7.0f); };
    auto pipeline = device->compile(kernel);
    if (!pipeline) {
        std::cerr << pipeline.error().describe();
        return 1;
    }
    auto out = device->create_buffer<float>(11);
    CommandEncoder commands;
    if (!commands.dispatch((*pipeline)(out), 11u, 4u))
        return 1;
    auto submitted = device->submit(std::move(commands));
    if (!submitted || !submitted->wait())
        return 1;
    auto values = out.download();
    if (!values)
        return 1;
    for (auto value : *values)
        if (value != 7.0f)
            return 1;
}
