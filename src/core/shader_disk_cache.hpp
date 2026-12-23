#pragma once

#include <runes/shader_cache.hpp>
#include <functional>
#include <mutex>
#include <string>
#include <string_view>

namespace runes::detail {

// Backends own key construction, format validation and driver fallback. This
// layer owns the files, atomic publication and approximate per-device budget.
class ShaderDiskCache {
    using Path = std::filesystem::path;
    ShaderCacheOptions _options;
    std::string _suffix;
    std::mutex _mutex;
    std::uintmax_t _remaining{};
    bool owns(const Path &) const;
    void published(const Path &, std::uintmax_t);

  public:
    ShaderDiskCache(ShaderCacheOptions, std::string_view suffix);
    [[nodiscard]] bool enabled() const noexcept { return !_options.directory.empty() && _options.max_bytes; }
    [[nodiscard]] Path entry(std::string_view key, std::string_view suffix = {}) const;
    [[nodiscard]] bool readable(const Path &, std::uintmax_t max_entry) const noexcept;
    void touch(const Path &) const noexcept;
    void publish(const Path &, const std::function<bool(const Path &)> &write) noexcept;
};

} // namespace runes::detail
