#pragma once

#include <cstdint>
#include <filesystem>

namespace runes {

// A private directory per backend. Empty paths and zero budgets disable
// persistence, leaving per-device program reuse intact.
struct ShaderCacheOptions {
    std::filesystem::path directory;
    std::uintmax_t max_bytes{256u << 20};

    [[nodiscard]] ShaderCacheOptions with_fallback(const std::filesystem::path &legacy) const {
        return {directory.empty() ? legacy : directory, max_bytes};
    }
};

} // namespace runes
