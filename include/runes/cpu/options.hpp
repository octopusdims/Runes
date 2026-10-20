#pragma once
#include <atomic>
#include <cstdint>
#include <filesystem>
#include <memory>

namespace runes::cpu {
struct CompilationStatistics {
    std::atomic_uint64_t compilations{0};
    std::atomic_uint64_t cache_hits{0};
};
struct CpuOptions {
    // Zero selects hardware_concurrency, with a minimum of one worker.
    unsigned worker_threads{0};
    // An empty path disables persistent object caching.
    std::filesystem::path cache_directory;
    // Optional counters for reporting cold compilation and cache reuse.
    std::shared_ptr<CompilationStatistics> statistics;
    // Zero selects the host ISA width. Explicit widths: 1, 4, 8, 16.
    // Kernels requiring scalar execution still fall back to width one.
    unsigned vector_width{0};
};
} // namespace runes::cpu
