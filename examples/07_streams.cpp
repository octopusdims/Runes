#include <runes/backends/interpreter.hpp>
#ifdef RUNES_EXAMPLE_VULKAN
#include <runes/backends/vulkan.hpp>
#endif
#ifdef RUNES_EXAMPLE_METAL
#include <runes/backends/metal.hpp>
#endif

#include <array>
#include <iostream>
#include <stdexcept>

using namespace runes;

template <typename T> T require(std::expected<T, Error> result) {
    if (!result) {
        throw std::runtime_error{result.error().describe()};
    }
    return std::move(*result);
}
void require(std::expected<void, Error> result) {
    if (!result) {
        throw std::runtime_error{result.error().describe()};
    }
}

int main(int argc, char **argv) {
    try {
        Context context;
        require(context.register_backend("interpreter", interpreter::create_device));
#ifdef RUNES_EXAMPLE_METAL
        require(context.register_backend("metal", metal::create_device));
#endif
#ifdef RUNES_EXAMPLE_VULKAN
        require(context.register_backend("vulkan", [] { return vulkan::create_device(); }));
#endif
        auto device = require(context.create_device(argc > 1 ? argv[1] : "interpreter"));
        auto producer = require(device.create_stream());
        auto consumer = require(device.create_stream());
        auto values = device.create_buffer<std::uint32_t>(4);
        const std::array<std::uint32_t, 4> initial{1, 2, 3, 4};
        Kernel1D increment = [](BufferReadWrite<std::uint32_t> buffer) {
            auto i = dispatch_id().x;
            buffer.write(i, buffer.read(i) + 1u);
        };
        auto pipeline = require(device.compile(increment));
        CommandEncoder work;
        require(work.upload(values, std::span{initial}));
        require(work.dispatch(pipeline(values), 4, 4));
        auto submitted = require(producer.submit(std::move(work)));
        require(consumer.wait(submitted.event())); // Enqueues a dependency without a host wait.
        CommandEncoder readback;
        auto result = require(readback.download(values));
        require(consumer.submit(std::move(readback)));
        std::cout << device.name() << ':';
        for (auto value : require(result.wait())) {
            std::cout << ' ' << value;
        }
        std::cout << '\n';
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
