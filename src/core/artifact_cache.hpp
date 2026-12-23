#pragma once

#include "shader_disk_cache.hpp"
#include "program_encoding.hpp"
#include <bit>
#include <chrono>
#include <cstring>
#include <concepts>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace runes::detail {

// On-disk data only ever contains fixed-width little-endian words, lengths
// and bytes. Never persist an object representation or a live resource.
struct ArtifactWriter {
    std::string bytes;

    void byte(std::uint8_t value) { bytes.push_back(static_cast<char>(value)); }
    template <std::unsigned_integral T> void integer(T value) {
        if constexpr (std::endian::native == std::endian::big) value = std::byteswap(value);
        bytes.append(reinterpret_cast<const char *>(&value), sizeof(T));
    }
    void word(std::uint32_t value) { integer(value); }
    void count(std::size_t value) {
        if (value > UINT32_MAX) throw std::length_error("cache array too large");
        word(static_cast<std::uint32_t>(value));
    }
    void string(std::string_view text) {
        count(text.size());
        bytes.append(text);
    }
    void words(std::span<const std::uint32_t> values) {
        count(values.size());
        if (values.empty()) return;
        if constexpr (std::endian::native == std::endian::little)
            bytes.append(reinterpret_cast<const char *>(values.data()), values.size_bytes());
        else
            for (auto value : values) word(value);
    }

    template <typename Function>
    void program(std::string_view schema, const Function &source, std::uint64_t preparation_identity) {
        string(schema);
        integer(preparation_identity);
        auto sink = [&](std::uint8_t b) { byte(b); };
        ProgramEncoder{sink}.program(source);
    }
};

struct ArtifactReader {
    std::string_view data;
    static void require(bool ok) {
        if (!ok) throw std::invalid_argument("invalid cache entry");
    }
    std::string_view take(std::size_t n) {
        require(n <= data.size());
        auto result = data.substr(0, n);
        data.remove_prefix(n);
        return result;
    }
    template <std::unsigned_integral T> T integer() {
        T value;
        std::memcpy(&value, take(sizeof(T)).data(), sizeof(T));
        if constexpr (std::endian::native == std::endian::big) value = std::byteswap(value);
        return value;
    }
    std::uint32_t word() { return integer<std::uint32_t>(); }
    std::uint8_t byte() { return integer<std::uint8_t>(); }
    bool boolean() {
        auto value = byte();
        require(value <= 1);
        return value != 0;
    }
    template <typename T> T enumeration(T last) {
        const auto value = byte();
        require(value <= static_cast<std::uint8_t>(last));
        return static_cast<T>(value);
    }
    std::string string() { return std::string(take(word())); }
    std::uint32_t count(std::size_t min_element_size) {
        auto n = word();
        require(n <= data.size() / min_element_size);
        return n;
    }
    std::vector<std::uint32_t> words() {
        std::vector<std::uint32_t> result(count(sizeof(std::uint32_t)));
        if (!result.empty()) {
            if constexpr (std::endian::native == std::endian::little) {
                auto input = take(result.size() * sizeof(std::uint32_t));
                std::memcpy(result.data(), input.data(), input.size());
            } else {
                for (auto &value : result) value = word();
            }
        }
        return result;
    }
};

// The key and checksum cover different things. Verify the exact requested
// identity even if an otherwise valid entry has been moved to another path.
class ArtifactFile {
    ShaderDiskCache *_cache{};
    std::filesystem::path _path;
    std::string _identity;
    std::uint64_t _checksum_seed{};

  public:
    template <typename Key, typename Decode>
    bool lookup(ShaderDiskCache *cache, std::string_view suffix, Key key, Decode decode) noexcept {
        if (!cache || !cache->enabled()) return false;
        try {
            ArtifactWriter writer;
            key(writer);
            auto bytes = read(*cache, suffix, writer.bytes);
            if (bytes.empty()) return false;
            ArtifactReader reader{bytes};
            decode(reader);
            reader.require(reader.data.empty());
            cache->touch(_path);
            return true;
        } catch (const std::exception &) {
            return false;
        }
    }

    template <typename Encode> void publish(Encode encode) const noexcept {
        if (!_cache) return;
        try {
            ArtifactWriter writer;
            encode(writer);
            write(writer.bytes);
        } catch (const std::exception &) {
            // Persistence must never turn a successful compilation into failure.
        }
    }
  private:
    std::string read(ShaderDiskCache &cache, std::string_view suffix, std::string_view key);
    void write(std::string_view bytes) const;
};

inline double artifact_elapsed_ms(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}

struct ArtifactStats {
    std::optional<bool> hit;
    std::optional<double> lookup_ms;
    std::optional<double> build_ms;
};

template <typename Key, typename Decode, typename Compile, typename Encode>
auto cached_artifact(ShaderDiskCache *cache, std::string_view suffix, ArtifactStats &stats,
                     Key key, Decode decode, Compile compile, Encode encode) -> decltype(compile()) {
    using Clock = std::chrono::steady_clock;
    stats = {};
    ArtifactFile file;
    if (cache && cache->enabled()) {
        const auto start = Clock::now();
        typename decltype(compile())::value_type result;
        stats.hit = file.lookup(cache, suffix, key, [&](ArtifactReader &reader) { result = decode(reader); });
        stats.lookup_ms = artifact_elapsed_ms(start);
        if (*stats.hit) return result;
    }
    const auto start = Clock::now();
    auto result = compile();
    stats.build_ms = artifact_elapsed_ms(start);
    if (result) file.publish([&](ArtifactWriter &writer) { encode(writer, *result); });
    return result;
}

} // namespace runes::detail
