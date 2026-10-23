// Expected values: official xxHash v0.8.3 XXH64, seed zero, 64 little-endian bytes.
// Oracle generator SHA-256: ba7abe60a3ac07ab56d7d44b729b4c32db48b41f497e29fc82fd0246b7e8b2d3
// Oracle output SHA-256: 59e9191445df83ff8abb3aa1287c26f40cea79e3b84c2be6e86aae11c8894913
// Upstream header SHA-256: 17973c0dc49d9854ca26caa191f0e12f7a424b68858d9a78de3860d959d85e4b
#include "../src/ir/semantic_word_hash.hpp"
#include <array>
#include <cstdint>
#include <iostream>
#include <utility>

using Key = std::array<std::uint32_t, 16>;
static_assert(sizeof(Key) == 64);
static_assert(runes::ir::detail::semantic_word_hash64(Key{}) == 0x257b09a147b82a19ull);

int main() {
    std::array<Key, 8> inputs{};
    inputs[1].fill(1u);
    inputs[2].fill(~0u);
    for (unsigned i = 0; i < 16; ++i)
        inputs[3][i] = (4 * i) | ((4 * i + 1) << 8) | ((4 * i + 2) << 16) | ((4 * i + 3) << 24);
    inputs[4] = inputs[3];
    for (unsigned i = 0; i < 16; i += 2) std::swap(inputs[4][i], inputs[4][i + 1]);
    inputs[5][0] = 1u;
    inputs[6][15] = 0x80000000u;
    for (unsigned i = 0; i < 16; ++i) inputs[7][i] = (i & 1) ? 0x89abcdefu : 0x01234567u;

    constexpr std::array<std::uint64_t, 8> expected64{
        0x257b09a147b82a19ull, 0x8d5ca63021f08b24ull, 0x2e54fae2959dbb84ull, 0xf7c67301db6713f0ull,
        0x6372e1003b32e054ull, 0x0e013aef6a0d56a0ull, 0x7cb3cef393dae225ull, 0x589fdda76d883d1cull};
    constexpr std::array<std::uint32_t, 8> expected_fold32{0x62c323b8u, 0xacac2d14u, 0xbbc94166u, 0x2ca160f1u,
                                                           0x58400154u, 0x640c6c4fu, 0xef692cd6u, 0x3517e0bbu};
    for (unsigned i = 0; i < inputs.size(); ++i) {
        const auto actual64 = runes::ir::detail::semantic_word_hash64(inputs[i]);
        const auto actual = runes::ir::detail::semantic_word_hash(inputs[i]);
        const auto expected = sizeof(std::size_t) < sizeof(std::uint64_t) ? static_cast<std::size_t>(expected_fold32[i])
                                                                          : static_cast<std::size_t>(expected64[i]);
        if (actual64 != expected64[i] || actual != expected) {
            std::cerr << "semantic word hash fixed-vector mismatch at " << i << '\n';
            return 1;
        }
    }
    std::cout << "8 semantic word hash vectors passed; size_t=" << sizeof(std::size_t) * 8 << '\n';
}
