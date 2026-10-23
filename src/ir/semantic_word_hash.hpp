#pragma once

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>

namespace runes::ir::detail {

// XXH64, seed zero, specialized to the 64 canonical bytes of a semantic key.
// Input words are packed explicitly, independent of host alignment/endianness.
// This is a transient hash-table index, never a persisted identity. Full key
// equality remains authoritative, including when two keys have the same hash.
// Algorithm: https://github.com/Cyan4973/xxHash/blob/v0.8.3/doc/xxhash_spec.md
// The corresponding upstream license is preserved in third_party/licenses/xxHash.txt.
constexpr std::uint64_t semantic_word_hash64(const std::array<std::uint32_t, 16> &words) noexcept {
    constexpr std::uint64_t p1 = 0x9e3779b185ebca87ull;
    constexpr std::uint64_t p2 = 0xc2b2ae3d27d4eb4full;
    constexpr std::uint64_t p3 = 0x165667b19e3779f9ull;
    constexpr std::uint64_t p4 = 0x85ebca77c2b2ae63ull;
    const auto round = [](std::uint64_t accumulator, std::uint64_t lane) {
        return std::rotl(accumulator + lane * p2, 31) * p1;
    };
    std::array<std::uint64_t, 4> lanes{p1 + p2, p2, 0, std::uint64_t{0} - p1};
    for (unsigned stripe = 0; stripe < 2; ++stripe)
        for (unsigned lane = 0; lane < 4; ++lane) {
            const auto index = stripe * 8 + lane * 2;
            const auto value = std::uint64_t{words[index]} | (std::uint64_t{words[index + 1]} << 32);
            lanes[lane] = round(lanes[lane], value);
        }
    auto hash = std::rotl(lanes[0], 1) + std::rotl(lanes[1], 7) + std::rotl(lanes[2], 12) + std::rotl(lanes[3], 18);
    for (const auto lane : lanes) hash = (hash ^ round(0, lane)) * p1 + p4;
    hash += 64;
    hash ^= hash >> 33;
    hash *= p2;
    hash ^= hash >> 29;
    hash *= p3;
    return hash ^ (hash >> 32);
}

constexpr std::size_t semantic_word_hash(const std::array<std::uint32_t, 16> &words) noexcept {
    const auto hash = semantic_word_hash64(words);
    if constexpr (sizeof(std::size_t) < sizeof(hash))
        return static_cast<std::size_t>(hash ^ (hash >> 32));
    else
        return static_cast<std::size_t>(hash);
}

} // namespace runes::ir::detail
