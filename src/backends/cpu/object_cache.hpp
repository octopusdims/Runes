#pragma once

#include "lowering.hpp"
#include "core/shader_disk_cache.hpp"
#include <array>
#include <atomic>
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

namespace runes::cpu::detail {
inline std::string digest(llvm::StringRef bytes, llvm::StringRef identity = {}) {
    llvm::SHA256 hash;
    hash.update(identity);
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
    std::shared_ptr<runes::detail::ShaderDiskCache> disk;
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
    ObjectCache(const CpuOptions &options, std::shared_ptr<runes::detail::ShaderDiskCache> storage)
        : disk(std::move(storage)), statistics(options.statistics) {}
    bool enabled() const { return disk && disk->enabled(); }
    std::optional<CachedObject> lookup(const std::string &identity) {
        if (!enabled()) return {};
        const auto path = disk->entry(identity);
        constexpr std::streamoff limit = 128 << 20;
        constexpr std::size_t header_size = 7 * sizeof(std::uint64_t);
        if (!disk->readable(path, limit)) return {};
        std::ifstream input(path, std::ios::binary | std::ios::ate);
        const std::streamoff length = input.tellg();
        if (length <= 72 + static_cast<std::streamoff>(header_size) || length > limit) return {};
        input.seekg(0);
        char magic[8];
        if (!input.read(magic, 8) || std::string_view(magic, 8) != "RUNESCP4") return {};
        std::string checksum(64, '\0');
        if (!input.read(checksum.data(), 64)) return {};
        std::string payload(static_cast<std::size_t>(length - 72), '\0');
        if (!input.read(payload.data(), length - 72) || checksum != digest(payload, identity)) return {};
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
        disk->touch(path);
        if (statistics) statistics->cache_hits.fetch_add(1, std::memory_order_relaxed);
        const auto offset = header_size + static_cast<std::size_t>(source_size);
        return CachedObject{llvm::MemoryBuffer::getMemBufferCopy(
                                llvm::StringRef(payload.data() + offset, payload.size() - offset), identity),
                            payload.substr(header_size, static_cast<std::size_t>(source_size)), restored};
    }
    // The compiler performs the only lookup before running the optimizer.
    std::unique_ptr<llvm::MemoryBuffer> getObject(const llvm::Module *) override { return {}; }
    void source(const std::string &value, LoweringResult lowering) {
        if (!enabled()) return;
        generated_source = value;
        layout = lowering;
    }
    void notifyObjectCompiled(const llvm::Module *module, llvm::MemoryBufferRef object) override {
        compiled_bytes.fetch_add(object.getBufferSize(), std::memory_order_relaxed);
        if (statistics) statistics->compilations.fetch_add(1, std::memory_order_relaxed);
        if (!enabled()) return;
        const auto &identity = module->getModuleIdentifier();
        disk->publish(disk->entry(identity), [&](const auto &temporary) {
            std::ofstream out(temporary, std::ios::binary | std::ios::trunc);
            if (!out) return false;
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
            const auto checksum = digest(payload, identity);
            out.write("RUNESCP4", 8);
            out.write(checksum.data(), checksum.size());
            out.write(payload.data(), payload.size());
            out.close();
            return bool(out);
        });
    }
};
} // namespace runes::cpu::detail
