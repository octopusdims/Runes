#pragma once

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <mutex>
#include <string_view>
#include <vector>

namespace runes::vulkan::detail {

// File times approximate recency across processes. Only evict our versioned
// entries, never a user file with the same extension or a link to another file.
class PipelineCacheBudget {
    using Path = std::filesystem::path;
    using Time = std::filesystem::file_time_type;
    struct Candidate {
        Path path;
        Time time;
        std::uintmax_t bytes;
    };
    std::mutex _mutex;
    std::uintmax_t _remaining{};
    const std::uintmax_t _limit;

    static bool owned(std::string_view name) {
        if (!name.starts_with("v1-") || !name.ends_with(".rnvk")) return false;
        name.remove_prefix(3);
        name.remove_suffix(5);
        const auto dash = name.find('-');
        const auto key = [](std::string_view s) {
            return !s.empty() && s.size() <= 64 && !(s.size() % 2) &&
                   s.find_first_not_of("0123456789abcdef") == std::string_view::npos;
        };
        return dash != name.npos && key(name.substr(0, dash)) && key(name.substr(dash + 1));
    }

  public:
    explicit PipelineCacheBudget(std::uintmax_t limit = 256u << 20) : _limit{limit} {}

    static void touch(const Path &file) noexcept {
        namespace fs = std::filesystem;
        std::error_code ec;
        if (!fs::is_regular_file(fs::symlink_status(file, ec))) return;
        const auto now = Time::clock::now();
        const auto previous = fs::last_write_time(file, ec);
        if (!ec && previous < now - std::chrono::minutes(10)) fs::last_write_time(file, now, ec);
    }

    // Charge the entire write even on replacement. A scan corrects the
    // estimate on first publish and when this device runs out of headroom.
    // Other processes can publish concurrently, so the limit is soft.
    void published(const Path &file, std::uintmax_t bytes) {
        namespace fs = std::filesystem;
        std::lock_guard lock{_mutex};
        if (bytes <= _remaining) {
            _remaining -= bytes;
            return;
        }
        _remaining = 0;
        std::vector<Candidate> candidates;
        std::uintmax_t used = bytes;
        for (const auto &entry : fs::directory_iterator(file.parent_path())) {
            std::error_code ec;
            if (entry.path() == file || !owned(entry.path().filename().string()) ||
                !fs::is_regular_file(entry.symlink_status(ec))) continue;
            const auto size = entry.file_size(ec);
            if (ec) continue;
            const auto time = entry.last_write_time(ec);
            if (ec) continue;
            used += size;
            candidates.push_back({entry.path(), time, size});
        }
        if (used > _limit) {
            std::sort(candidates.begin(), candidates.end(), [](const auto &a, const auto &b) {
                return a.time < b.time || (a.time == b.time && a.path < b.path);
            });
            for (const auto &c : candidates) {
                if (used <= _limit - _limit / 8) break;
                std::error_code ec;
                if (fs::last_write_time(c.path, ec) != c.time || ec) continue;
                if (fs::remove(c.path, ec)) used -= c.bytes;
            }
        }
        if (used < _limit) _remaining = _limit - used;
    }
};
} // namespace runes::vulkan::detail
