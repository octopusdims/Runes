#include "artifact_cache.hpp"
#include <fstream>

namespace runes::detail {
namespace {
// Non-cryptographic hashes for trusted, application-private storage. Two
// seeded XXH64 passes identify a request, a third detects payload corruption.
// XXH64 specification and license: third_party/licenses/xxHash.txt.
std::uint64_t hash_bytes(std::string_view input, std::uint64_t seed) {
    constexpr std::uint64_t p1 = 0x9e3779b185ebca87ull, p2 = 0xc2b2ae3d27d4eb4full;
    constexpr std::uint64_t p3 = 0x165667b19e3779f9ull, p4 = 0x85ebca77c2b2ae63ull, p5 = 0x27d4eb2f165667c5ull;
    const auto round = [](std::uint64_t acc, std::uint64_t word) { return std::rotl(acc + word * p2, 31) * p1; };
    ArtifactReader r{input};
    auto value = seed + p5;
    if (input.size() >= 32) {
        std::uint64_t lanes[]{seed + p1 + p2, seed + p2, seed, seed - p1};
        while (r.data.size() >= 32)
            for (auto &lane : lanes) lane = round(lane, r.integer<std::uint64_t>());
        value = std::rotl(lanes[0], 1) + std::rotl(lanes[1], 7) + std::rotl(lanes[2], 12) + std::rotl(lanes[3], 18);
        for (auto lane : lanes) value = (value ^ round(0, lane)) * p1 + p4;
    }
    value += input.size();
    while (r.data.size() >= 8)
        value = std::rotl(value ^ round(0, r.integer<std::uint64_t>()), 27) * p1 + p4;
    if (r.data.size() >= 4) value = std::rotl(value ^ (r.word() * p1), 23) * p2 + p3;
    while (!r.data.empty()) value = std::rotl(value ^ (r.byte() * p5), 11) * p1;
    value = (value ^ (value >> 33)) * p2;
    value = (value ^ (value >> 29)) * p3;
    return value ^ (value >> 32);
}
std::string hex(std::uint64_t value) {
    std::string text(16, '0');
    for (auto &c : text) {
        c = "0123456789abcdef"[value >> 60];
        value <<= 4;
    }
    return text;
}
constexpr std::uintmax_t max_file_size = 128u << 20;
} // namespace

std::string ArtifactFile::read(ShaderDiskCache &cache, std::string_view suffix, std::string_view key) {
    const auto a = hash_bytes(key, 0), b = hash_bytes(key, 1);
    _path = cache.entry(hex(a) + "-" + hex(b), suffix);
    ArtifactWriter header;
    header.string("RunesArtifact/1");
    header.string(suffix);
    header.integer(a);
    header.integer(b);
    _identity = std::move(header.bytes);
    _checksum_seed = a ^ b;
    _cache = &cache;
    if (!cache.readable(_path, max_file_size)) return {};
    std::ifstream file(_path, std::ios::binary | std::ios::ate);
    const auto length = file.tellg();
    if (length <= 0 || static_cast<std::uintmax_t>(length) > max_file_size) return {};
    file.seekg(0);
    std::string bytes(static_cast<std::size_t>(length), '\0');
    if (!file.read(bytes.data(), length) || !bytes.starts_with(_identity)) return {};
    ArtifactReader r{bytes};
    r.take(_identity.size());
    const auto expected = r.integer<std::uint64_t>();
    if (expected != hash_bytes(r.data, _checksum_seed)) return {};
    bytes.erase(0, bytes.size() - r.data.size());
    return bytes;
}

void ArtifactFile::write(std::string_view payload) const {
    if (payload.size() + _identity.size() + sizeof(std::uint64_t) > max_file_size) return;
    ArtifactWriter header{_identity};
    header.integer(hash_bytes(payload, _checksum_seed));
    _cache->publish(_path, [&](const auto &tmp) {
        std::ofstream file(tmp, std::ios::binary);
        file.write(header.bytes.data(), header.bytes.size());
        file.write(payload.data(), payload.size());
        file.close();
        return bool(file);
    });
}
} // namespace runes::detail
