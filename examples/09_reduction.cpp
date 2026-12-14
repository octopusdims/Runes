// 09_reduction.cpp
// Multi-backend integer sum reduction built on `common/reduction.hpp`
// (64-lane group partials on device + exact uint64 host aggregation).
//
// Usage: runes-reduction [--backend interpreter|cpu|vulkan|metal] [--count N]

#include "common/example_helpers.hpp"
#include "common/reduction.hpp"

#include <charconv>
#include <cstdint>
#include <iostream>
#include <string_view>
#include <vector>

using namespace runes;
using namespace runes::examples;

int main(int argc, char **argv) {
    return run_example([&] {
        if (has_flag(argc, argv, "--help")) {
            std::cout << "Runes sum: 64-lane group partials + host aggregation\n"
                         "  --backend interpreter|cpu|vulkan|metal  (default interpreter)\n"
                         "  --count N                               (default 4097; zero is supported)\n";
            return;
        }

        const auto backend = parse_backend_arg(argc, argv, "interpreter");
        std::uint32_t count = 4097u;
        if (auto count_arg = parse_value_arg(argc, argv, "--count")) {
            const auto parsed =
                std::from_chars(count_arg->data(), count_arg->data() + count_arg->size(), count);
            check(parsed.ec == std::errc{} && parsed.ptr == count_arg->data() + count_arg->size(),
                  "invalid --count value");
        }

        auto device = create_device_or_skip(backend);

        std::vector<std::uint32_t> input(count);
        std::uint64_t expected = 0;
        for (std::uint32_t i = 0; i < count; ++i) {
            input[i] = i % 17u;
            expected += input[i];
        }

        const auto sum = require(workloads::reduce_sum(device, input));
        check(sum == expected, "reduction sum did not match scalar reference");

        std::cout << device.name() << ": " << count << " values, sum=" << sum
                  << " (reference " << expected << ")\n";
    });
}
