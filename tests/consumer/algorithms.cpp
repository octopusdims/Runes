#include <runes/algorithms.hpp>
#include <runes/backends/interpreter.hpp>
#include <array>
int main() {
    using namespace runes;
    using namespace runes::algorithms;
    auto device = interpreter::create_device();
    const std::array<float, 3> values{1, 2, 3};
    auto input = device.create_buffer<float>(std::span{values});
    if (!input) return 1;
    auto output = device.create_buffer<float>(3);
    auto map = prepare_map(device, std::tuple{read_view(*input)}, std::tuple{write_view(output)},
                           [](Float x) { return std::tuple{x * x}; });
    if (!map) return 2;
    CommandEncoder encoder;
    if (!map->encode(encoder)) return 3;
    auto submitted = device.submit(std::move(encoder));
    if (!submitted || !submitted->wait()) return 4;
    auto actual = output.download();
    return actual && *actual == std::vector<float>{1, 4, 9} ? 0 : 5;
}
