#pragma once
#include <atomic>
#include <cstdint>
#include <filesystem>
#include <runes/shader_cache.hpp>
#include <memory>

namespace runes::cpu {
struct CompilationStatistics {
    std::atomic_uint64_t compilations{0};
    std::atomic_uint64_t cache_hits{0};
};
struct CpuOptions {
    // Zero selects hardware_concurrency, with a minimum of one worker.
    unsigned worker_threads{0};
    // Legacy path, used if shader_cache.directory is empty.
    std::filesystem::path cache_directory;
    // Optional counters for reporting cold compilation and cache reuse.
    std::shared_ptr<CompilationStatistics> statistics;
    // Overrides the legacy directory when supplied.
    ShaderCacheOptions shader_cache;
};
} // namespace runes::cpu
