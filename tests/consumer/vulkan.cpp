#include <runes/backends/vulkan.hpp>
#include <iostream>
int main() {
    auto device = runes::vulkan::create_device();
    if (!device) {
        std::cerr << device.error().describe();
        return device.error().code == runes::ErrorCode::backend_unavailable ? 77 : 1;
    }
    runes::Kernel1D kernel = [](runes::BufferWrite<float> output) {
        output.write(runes::dispatch_id().x, 3.0f);
    };
    auto pipeline = device->compile(kernel);
    if (!pipeline)
        return 1;
    auto buffer = device->create_buffer<float>(7);
    runes::CommandEncoder commands;
    if (!commands.dispatch((*pipeline)(buffer), 7, 4))
        return 1;
    auto work = device->submit(std::move(commands));
    if (!work || !work->wait())
        return 1;
    auto values = buffer.download();
    return !values || *values != std::vector<float>(7, 3.0f);
}
