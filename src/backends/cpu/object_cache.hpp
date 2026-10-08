#pragma once

#include <atomic>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <optional>
#include <llvm/ExecutionEngine/ObjectCache.h>
#include <llvm/IR/Module.h>
#include <llvm/Support/MemoryBuffer.h>
#include <llvm/Support/SHA256.h>
#include <runes/cpu/options.hpp>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace runes::cpu::internal {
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

  public:
    struct CachedObject {
        std::unique_ptr<llvm::MemoryBuffer> object;
        std::string source;
    };
    explicit ObjectCache(const CpuOptions &options)
        : directory(options.cache_directory), statistics(options.statistics) {
        if (!directory.empty()) std::filesystem::create_directories(directory);
    }
    std::optional<CachedObject> lookup(const llvm::Module *module) {
        if (directory.empty()) return {};
        const auto path = directory / (module->getModuleIdentifier() + ".objcache");
        std::ifstream input(path, std::ios::binary);
        if (!input) return {};
        char magic[8];
        input.read(magic, 8);
        if (!input || std::string_view(magic, 8) != "RUNESCP2") return {};
        std::string checksum(64, '\0');
        input.read(checksum.data(), 64);
        if (!input) return {};
        std::string payload{std::istreambuf_iterator<char>(input), {}};
        if (payload.size() <= sizeof(std::uint64_t) || checksum != digest(payload)) return {};
        std::uint64_t source_size;
        std::memcpy(&source_size, payload.data(), sizeof(source_size));
        if (source_size >= payload.size() - sizeof(source_size)) return {};
        if (statistics) statistics->cache_hits.fetch_add(1, std::memory_order_relaxed);
        const auto offset = sizeof(source_size) + source_size;
        return CachedObject{
            llvm::MemoryBuffer::getMemBufferCopy(llvm::StringRef(payload.data() + offset, payload.size() - offset),
                                                 module->getModuleIdentifier()),
            payload.substr(sizeof(source_size), source_size)};
    }
    // The compiler performs the only lookup before running the optimizer.
    std::unique_ptr<llvm::MemoryBuffer> getObject(const llvm::Module *) override { return {}; }
    void source(std::string value) { generated_source = std::move(value); }
    void notifyObjectCompiled(const llvm::Module *module, llvm::MemoryBufferRef object) override {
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
            const std::uint64_t source_size = generated_source.size();
            std::string payload(reinterpret_cast<const char *>(&source_size), sizeof(source_size));
            payload += generated_source;
            payload.append(bytes.data(), bytes.size());
            const auto checksum = digest(payload);
            out.write("RUNESCP2", 8);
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
} // namespace runes::cpu::internal
