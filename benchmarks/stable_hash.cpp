#include <runes/dsl.hpp>
#include <runes/ir/translators/ast_to_ir.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <stdexcept>

using namespace runes;

namespace {

// Retain the previous dump-based implementation solely as a timing baseline.
std::uint64_t text_hash(const ir::Function &function) {
    const auto text = ir::dump(function);
    std::uint64_t hash = 1469598103934665603ull;
    for (const auto c : text) {
        hash ^= static_cast<unsigned char>(c);
        hash *= 1099511628211ull;
    }
    return hash;
}

template<typename Hash>
double measure(Hash hash, const ir::Function &function, unsigned iterations,
               std::uint64_t &checksum) {
    const auto start = std::chrono::steady_clock::now();
    for (unsigned i = 0; i < iterations; ++i) { checksum ^= hash(function) + i; }
    return std::chrono::duration<double, std::micro>(
               std::chrono::steady_clock::now() - start).count() / iterations;
}

} // namespace

int main() {
    std::uint64_t checksum = 0u;
    std::cout << "nodes  text_us/hash  structural_us/hash  speedup\n";
    for (const auto count : {64u, 512u, 4096u}) {
        const Kernel1D kernel = [count](BufferWrite<std::uint32_t> output) {
            Var<std::uint32_t> sum = 0u;
            for (std::uint32_t i = 0; i < count; ++i) { sum.store(sum.load() + (i)); }
            output.write(dispatch_id().x, sum.load());
        };
        if (kernel.build_error()) {
            throw std::runtime_error{kernel.build_error()->describe()};
        }
        auto lowered = ir::lower_entry(kernel.ast_ptr());
        if (!lowered) throw std::runtime_error{lowered.error().describe()};
        const auto &function = *lowered->function;
        const auto iterations = std::max(10u, 32'768u / count);
        std::array<double, 5> text_times{};
        std::array<double, 5> structural_times{};
        checksum ^= text_hash(function);
        checksum ^= ir::stable_hash(function);
        for (std::size_t sample = 0; sample < text_times.size(); ++sample) {
            text_times[sample] = measure(text_hash, function, iterations, checksum);
            structural_times[sample] = measure(ir::stable_hash, function, iterations, checksum);
        }
        std::sort(text_times.begin(), text_times.end());
        std::sort(structural_times.begin(), structural_times.end());
        std::cout << function.nodes.size() << "  " << std::fixed << std::setprecision(2)
                  << text_times[2] << "  " << structural_times[2] << "  "
                  << text_times[2] / structural_times[2] << "x\n";
    }
    std::cout << "checksum: " << checksum << '\n';
}
