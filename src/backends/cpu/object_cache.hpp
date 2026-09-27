#pragma once

#include <atomic>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <llvm/ExecutionEngine/ObjectCache.h>
#include <llvm/IR/Module.h>
#include <llvm/Support/MemoryBuffer.h>
#include <llvm/Support/SHA256.h>
#include <runes/cpu/options.hpp>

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

  public:
    explicit ObjectCache(const CpuOptions &options)
        : directory(options.cache_directory), statistics(options.statistics) {
        if (!directory.empty())
            std::filesystem::create_directories(directory);
    }
    std::unique_ptr<llvm::MemoryBuffer> getObject(const llvm::Module *module) override {
        if (directory.empty())
            return {};
        const auto path = directory / (module->getModuleIdentifier() + ".objcache");
        std::ifstream input(path, std::ios::binary);
        if (!input)
            return {};
        std::string checksum(64, '\0');
        input.read(checksum.data(), 64);
        if (!input)
            return {};
        std::string payload{std::istreambuf_iterator<char>(input), {}};
        if (payload.empty() || checksum != digest(payload))
            return {};
        if (statistics)
            statistics->cache_hits.fetch_add(1, std::memory_order_relaxed);
        return llvm::MemoryBuffer::getMemBufferCopy(payload, module->getModuleIdentifier());
    }
    void notifyObjectCompiled(const llvm::Module *module, llvm::MemoryBufferRef object) override {
        if (statistics)
            statistics->compilations.fetch_add(1, std::memory_order_relaxed);
        if (directory.empty())
            return;
        const auto path = directory / (module->getModuleIdentifier() + ".objcache");
        static std::atomic_uint64_t serial{0};
        auto temporary = path;
        temporary += "." +
                     std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) +
                     "." + std::to_string(serial.fetch_add(1)) + ".tmp";
        {
            std::ofstream out(temporary, std::ios::binary | std::ios::trunc);
            const auto bytes = object.getBuffer();
            const auto checksum = digest(bytes);
            out.write(checksum.data(), checksum.size());
            out.write(bytes.data(), bytes.size());
            out.close();
            if (!out) {
                std::error_code ignored;
                std::filesystem::remove(temporary, ignored);
                return;
            }
        }
        std::error_code error;
        std::filesystem::rename(temporary, path, error);
        if (error)
            std::filesystem::remove(temporary, error);
    }
};
} // namespace runes::cpu::internal
