#include "shader_disk_cache.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <utility>
#include <vector>
#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif

namespace runes::detail {
namespace fs = std::filesystem;
namespace {
using Time = fs::file_time_type;
bool valid_key(std::string_view key) {
    const auto hex = [](std::string_view s) {
        return !s.empty() && s.size() <= 64 && !(s.size() % 2) &&
               s.find_first_not_of("0123456789abcdef") == std::string_view::npos;
    };
    const auto dash = key.find('-');
    return dash == key.npos ? key.size() == 64 && hex(key)
                            : hex(key.substr(0, dash)) && hex(key.substr(dash + 1));
}
} // namespace

ShaderDiskCache::ShaderDiskCache(ShaderCacheOptions options, std::string_view suffix)
    : _options(std::move(options)), _suffix(suffix) {
    auto &directory = _options.directory;
    while (!directory.has_filename() && directory.has_relative_path()) directory = directory.parent_path();
}

ShaderDiskCache::Path ShaderDiskCache::entry(std::string_view key, std::string_view suffix) const {
    if (!enabled() || !valid_key(key)) return {};
    return _options.directory / ("v1-" + std::string(key) + (suffix.empty() ? _suffix : std::string{suffix}));
}

bool ShaderDiskCache::owns(const Path &file) const {
    const auto name = file.filename().generic_string();
    if (!name.starts_with("v1-")) return false;
    const auto dot = name.rfind('.');
    if (dot == name.npos || dot <= 3) return false;
    const auto suffix = std::string_view(name).substr(dot);
    if (suffix != _suffix && suffix != ".rnir" && !(_suffix == ".rnvk" && suffix == ".rnspv") &&
        !(_suffix == ".rnmetal" && suffix == ".rnmsl")) return false;
    return valid_key(std::string_view(name).substr(3, dot - 3));
}

bool ShaderDiskCache::readable(const Path &file, std::uintmax_t max_entry) const noexcept {
    std::error_code ec;
    if (!enabled() || !fs::is_regular_file(fs::symlink_status(file, ec))) return false;
    const auto size = fs::file_size(file, ec);
    return !ec && size > 0 && size <= std::min(max_entry, _options.max_bytes);
}

void ShaderDiskCache::touch(const Path &file) const noexcept {
    std::error_code ec;
    if (!fs::is_regular_file(fs::symlink_status(file, ec))) return;
    const auto now = Time::clock::now();
    const auto previous = fs::last_write_time(file, ec);
    if (!ec && previous < now - std::chrono::minutes(10)) fs::last_write_time(file, now, ec);
}

void ShaderDiskCache::publish(const Path &file, const std::function<bool(const Path &)> &write) noexcept {
    if (!enabled() || file.empty()) return;
    try {
        if (file.parent_path() != _options.directory || !owns(file)) return;
        fs::create_directories(_options.directory);
        static std::atomic_uint64_t sequence{};
#ifdef _WIN32
        const auto pid = _getpid();
#else
        const auto pid = getpid();
#endif
        // A private temporary directory keeps object streams and Metal's URL
        // serializer on the same filesystem without sharing a partial file.
        const auto temp = _options.directory / (".runes-" + std::to_string(pid) + "-" +
                                               std::to_string(sequence.fetch_add(1)) + ".tmp");
        const auto path = temp / file.filename();
        if (!fs::create_directory(temp)) return;
        struct Cleanup {
            const Path &path, &directory;
            ~Cleanup() {
                std::error_code ec;
                fs::remove(path, ec);
                fs::remove(directory, ec);
            }
        } cleanup{path, temp};
        if (!write(path) || !readable(path, _options.max_bytes)) return;
        const auto bytes = fs::file_size(path);
        fs::rename(path, file);
        published(file, bytes);
    } catch (const std::exception &) {
        // Storage is optional. The caller already has a working program.
    }
}

void ShaderDiskCache::published(const Path &file, std::uintmax_t bytes) {
    struct Candidate {
        Path path;
        Time time;
        std::uintmax_t size;
    };
    std::lock_guard lock{_mutex};
    if (bytes <= _remaining) {
        _remaining -= bytes;
        return;
    }
    _remaining = 0;
    std::vector<Candidate> candidates;
    auto used = bytes;
    const auto limit = _options.max_bytes;
    for (const auto &item : fs::directory_iterator(_options.directory)) {
        std::error_code ec;
        if (item.path() == file || !owns(item.path()) || !fs::is_regular_file(item.symlink_status(ec))) continue;
        const auto size = item.file_size(ec);
        if (ec) continue;
        const auto time = item.last_write_time(ec);
        if (ec) continue;
        used += size;
        candidates.push_back({item.path(), time, size});
    }
    if (used > limit) {
        std::sort(candidates.begin(), candidates.end(), [](const auto &a, const auto &b) {
            return a.time < b.time || (a.time == b.time && a.path < b.path);
        });
        for (const auto &c : candidates) {
            if (used <= limit - limit / 8) break;
            std::error_code ec;
            if (!fs::is_regular_file(fs::symlink_status(c.path, ec)) ||
                fs::last_write_time(c.path, ec) != c.time || ec) continue;
            if (fs::remove(c.path, ec)) used -= c.size;
        }
    }
    if (used < limit) _remaining = limit - used;
}
} // namespace runes::detail
