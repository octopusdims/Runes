#include "../common/backend_device.hpp"
#include <array>
#include <iostream>
#include <stdexcept>

using namespace runes;
namespace {
template<typename T> T require(std::expected<T, Error> result) {
    if (!result) throw std::runtime_error{result.error().describe()};
    return std::move(*result);
}
void require(std::expected<void, Error> result) {
    if (!result) throw std::runtime_error{result.error().describe()};
}
using Contract = ResourceContract<Resource<"input", BufferRead<float>>,
                                  Resource<"output", BufferWrite<float>>>;
}
int main(int argc, char **argv) {
    auto available = tests::create_device(argc > 1 ? argv[1] : "");
    if (!available) return 77;
    try {
        auto device = std::move(*available);
        Callable<float(float)> twice = [](Float value) { return value * 2.f; };
        auto kernel = make_kernel<1, Contract>([&](Resources<Contract> resources) {
            const auto i = dispatch_id().x;
            resources.get<"output">().write(i, twice(resources.get<"input">().read(i)));
        });
        auto pipeline = require(device.compile(kernel));
        auto input = device.create_buffer<float>(4);
        require(input.upload(std::array{1.f, 2.f, 3.f, 4.f}));
        auto output = device.create_buffer<float>(4);
        auto named = bind<"input">(input);
        auto moved_input = std::move(input);
        // Both a saved named binding and a finished set survive handle reassignment.
        auto resources = bind_resources<Contract>(bind<"output">(output), named);
        moved_input = {};
        CommandEncoder commands;
        require(commands.dispatch(pipeline(resources), 4u, 1u));
        require(require(device.submit(std::move(commands))).wait());
        if (require(output.download()) != std::vector<float>{2.f, 4.f, 6.f, 8.f})
            throw std::runtime_error{"named kernel did not preserve resource order or ownership"};
        auto other = interpreter::create_device();
        auto foreign = other.create_buffer<float>(4);
        CommandEncoder invalid;
        require(invalid.dispatch(pipeline(bind_resources<Contract>(bind<"input">(foreign), bind<"output">(output))), 4u, 1u));
        auto result = device.submit(std::move(invalid));
        if (result || result.error().code != ErrorCode::invalid_binding)
            throw std::runtime_error{"named resources accepted a different device"};
        auto empty = make_kernel<1, EmptyResources>([](Resources<EmptyResources>) {});
        auto empty_pipeline = require(device.compile(empty));
        CommandEncoder empty_commands;
        require(empty_commands.dispatch(empty_pipeline(ResourceSet<EmptyResources>{}), 1u, 1u));
        require(require(device.submit(std::move(empty_commands))).wait());
        std::cout << "Named resources preserve order, ownership and device validation\n";
    } catch (const std::exception &e) { std::cerr << e.what() << '\n'; return 1; }
}
