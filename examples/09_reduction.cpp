#include "common/reduction.hpp"
#include <runes/backends/interpreter.hpp>
#ifdef RUNES_EXAMPLE_VULKAN
#include <runes/backends/vulkan.hpp>
#endif
#ifdef RUNES_EXAMPLE_METAL
#include <runes/backends/metal.hpp>
#endif

#include <charconv>
#include <cmath>
#include <iostream>
#include <string_view>
#include <vector>

using namespace runes;

int main(int argc, char **argv) {
    try {
        std::string_view backend = "interpreter";
        std::uint32_t count = 4097u;
        for (int i = 1; i < argc; ++i) {
            const std::string_view option = argv[i];
            if (option == "--help") {
                std::cout << "Runes sum: 64-lane group partials + host aggregation\n"
                             "  --backend interpreter|vulkan|metal  (default interpreter)\n"
                             "  --count N                           (default 4097; zero is supported)\n";
                return 0;
            }
            if (++i == argc) { throw std::runtime_error{"missing option value"}; }
            const std::string_view value = argv[i];
            if (option == "--backend") { backend = value; }
            else if (option == "--count") {
                const auto parsed = std::from_chars(value.data(), value.data() + value.size(), count);
                if (parsed.ec != std::errc{} || parsed.ptr != value.data() + value.size()) {
                    throw std::runtime_error{"invalid --count"};
                }
            } else { throw std::runtime_error{"unknown option: " + std::string{option}}; }
        }
        Context context;
        (void)context.register_backend("interpreter", [] { return std::expected<Device, Error>{interpreter::create_device()}; });
#ifdef RUNES_EXAMPLE_VULKAN
        (void)context.register_backend("vulkan", [] { return vulkan::create_device(); });
#endif
#ifdef RUNES_EXAMPLE_METAL
        (void)context.register_backend("metal", metal::create_device);
#endif
        auto device = context.create_device(backend);
        if (!device) {
            std::cerr << device.error().describe() << '\n';
            return device.error().code == ErrorCode::backend_unavailable ? 77 : 1;
        }
        std::vector<std::uint32_t> input(count);
        std::uint64_t expected = 0;
        for (std::uint32_t i = 0; i < count; ++i) {
            input[i] = i % 17u;
            expected += input[i];
        }
        auto sum = examples::workloads::reduce_sum(*device, input);
        if (!sum) { std::cerr << sum.error().describe() << '\n'; return 1; }
        if (*sum != expected) {
            std::cerr << "reduction did not match its scalar reference\n"; return 1;
        }
        std::cout << device->name() << ": " << count << " values, sum=" << *sum
                  << " (scalar reference " << expected << ")\n";
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n'; return 1;
    }
}
