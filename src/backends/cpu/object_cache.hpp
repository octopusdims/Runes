#pragma once

#include "lowering.hpp"
#include <array>
#include <atomic>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <optional>
#include <llvm/ExecutionEngine/ObjectCache.h>
#include <llvm/IR/Module.h>
#include <llvm/Support/MemoryBuffer.h>
#include <llvm/Support/SHA256.h>
#include <runes/backends/cpu_options.hpp>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace runes::cpu::detail {
inline std::string digest(llvm::StringRef bytes) {
    llvm::SHA256 hash;
    hash.update(bytes);
    const auto value = hash.final();
    constexpr char hex[] = "0123456789abcdef";
    std::string result;
    for (auto byte : value) {
        result += hex[byte >> 4];
        result += hex[byte & 15];
    }
    return result;
}

// The key contains validated IR, target, LLVM version, compiler policy and ABI.
// Payload checksums reject truncated/corrupt entries before handing them to LLVM.
class ObjectCache final : public llvm::ObjectCache {
    std::filesystem::path directory;
    std::shared_ptr<CompilationStatistics> statistics;
    std::string generated_source;
    LoweringResult layout;

  public:
    std::atomic_size_t compiled_bytes{};
    struct CachedObject {
        std::unique_ptr<llvm::MemoryBuffer> object;
        std::string source;
        LoweringResult layout;
    };
    explicit ObjectCache(const CpuOptions &options)
        : directory(options.cache_directory), statistics(options.statistics) {
        if (!directory.empty()) std::filesystem::create_directories(directory);
    }
    std::optional<CachedObject> lookup(const std::string &identity) {
        if (directory.empty()) return {};
        const auto path = directory / (identity + ".objcache");
        std::ifstream input(path, std::ios::binary);
        if (!input) return {};
        char magic[8];
        input.read(magic, 8);
        if (!input || std::string_view(magic, 8) != "RUNESCP3") return {};
        std::string checksum(64, '\0');
        input.read(checksum.data(), 64);
        if (!input) return {};
        std::string payload{std::istreambuf_iterator<char>(input), {}};
        constexpr std::size_t header_size = 7 * sizeof(std::uint64_t);
        if (payload.size() <= header_size || checksum != digest(payload)) return {};
        std::array<std::uint64_t, 7> fields{};
        for (std::size_t i = 0; i < fields.size(); ++i)
            for (unsigned j = 0; j < 8; ++j)
                fields[i] |= std::uint64_t{static_cast<unsigned char>(payload[i * 8 + j])} << (j * 8);
        const auto source_size = fields[6];
        if (!fields[0] || fields[0] > std::numeric_limits<unsigned>::max() || fields[4] > 1 ||
            source_size >= payload.size() - header_size)
            return {};
        for (unsigned i : {1u, 2u, 3u, 5u})
            if (fields[i] > std::numeric_limits<std::size_t>::max()) return {};
        if (fields[4] && fields[5] >= fields[1]) return {};
        LoweringResult restored{static_cast<unsigned>(fields[0]),
                                static_cast<std::size_t>(fields[1]),
                                static_cast<std::size_t>(fields[2]),
                                static_cast<std::size_t>(fields[3]),
                                fields[4] != 0,
                                static_cast<std::size_t>(fields[5])};
        if (statistics) statistics->cache_hits.fetch_add(1, std::memory_order_relaxed);
        const auto offset = header_size + static_cast<std::size_t>(source_size);
        return CachedObject{llvm::MemoryBuffer::getMemBufferCopy(
                                llvm::StringRef(payload.data() + offset, payload.size() - offset), identity),
                            payload.substr(header_size, static_cast<std::size_t>(source_size)), restored};
    }
    // The compiler performs the only lookup before running the optimizer.
    std::unique_ptr<llvm::MemoryBuffer> getObject(const llvm::Module *) override { return {}; }
    void source(const std::string &value, LoweringResult lowering) {
        if (directory.empty()) return;
        generated_source = value;
        layout = lowering;
    }
    void notifyObjectCompiled(const llvm::Module *module, llvm::MemoryBufferRef object) override {
        compiled_bytes.fetch_add(object.getBufferSize(), std::memory_order_relaxed);
        if (statistics) statistics->compilations.fetch_add(1, std::memory_order_relaxed);
        if (directory.empty()) return;
        const auto path = directory / (module->getModuleIdentifier() + ".objcache");
        static std::atomic_uint64_t serial{0};
        auto temporary = path;
        temporary += "." + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + "." +
                     std::to_string(serial.fetch_add(1)) + ".tmp";
        {
            std::ofstream out(temporary, std::ios::binary | std::ios::trunc);
            const auto bytes = object.getBuffer();
            std::string payload;
            for (auto value : std::array<std::uint64_t, 7>{layout.segment_count, layout.local_words,
                                                           layout.private_words, layout.shared_words, layout.resumable,
                                                           layout.continuation_word, generated_source.size()})
                for (unsigned i = 0; i < 8; ++i) {
                    payload.push_back(static_cast<char>(value & 0xffu));
                    value >>= 8;
                }
            payload += generated_source;
            payload.append(bytes.data(), bytes.size());
            const auto checksum = digest(payload);
            out.write("RUNESCP3", 8);
            out.write(checksum.data(), checksum.size());
            out.write(payload.data(), payload.size());
            out.close();
            if (!out) {
                std::error_code ignored;
                std::filesystem::remove(temporary, ignored);
                return;
            }
        }
        std::error_code error;
#ifdef _WIN32
        if (!MoveFileExW(temporary.c_str(), path.c_str(), MOVEFILE_REPLACE_EXISTING))
            std::filesystem::remove(temporary, error);
#else
        std::filesystem::rename(temporary, path, error);
        if (error) std::filesystem::remove(temporary, error);
#endif
    }
};
} // namespace runes::cpu::detail
