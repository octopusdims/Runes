#pragma once

#include "compile_cache.hpp"
#include <array>
#include <cstdint>
#include <map>
#include <memory>

namespace runes::compiler { struct PreparedEntry; }

namespace runes::detail {

// Live wrappers own a device. Keep them weak, while retaining only detached
// native programs in the LRU. A live hit also refreshes the native program.
// Backend compilation runs outside both locks, once per semantic key.
template<class Key, class Program, class Pipeline>
class RecentPrograms {
    using Native = std::shared_ptr<Program>;
    using Wrapper = std::shared_ptr<Pipeline>;
    CompileCache<Key, Native> _programs;
    std::mutex _mutex;
    std::map<Key, std::weak_ptr<Pipeline>> _live;
    std::size_t _sweep_at{16};
    struct Hash {
        std::weak_ptr<const compiler::PreparedEntry> entry;
        std::uint64_t value{};
    };
    std::array<Hash, 8> _hashes;
    std::size_t _next{};

  public:
    // Avoid walking the whole IR again on a preparation hit. Fresh raw IR
    // requests always have a new PreparedEntry, even with optimization off.
    template<class Encode>
    std::uint64_t hash(const std::shared_ptr<const compiler::PreparedEntry> &entry, Encode encode) {
        std::unique_lock lock{_mutex};
        for (const auto &saved : _hashes)
            if (saved.entry.lock() == entry) return saved.value;
        lock.unlock();
        const auto value = encode();
        lock.lock();
        _hashes[_next++ % _hashes.size()] = {entry, value};
        return value;
    }

    template<class Build, class Wrap>
    std::expected<Wrapper, Error> get(const Key &key, bool &hit, Build build, Wrap wrap) {
        auto program = _programs.get(key, hit, [&]() -> std::expected<Native, Error> {
            {
                std::scoped_lock lock{_mutex};
                // A caller may keep a pipeline alive beyond LRU eviction.
                if (auto found = _live.find(key); found != _live.end()) {
                    if (auto pipeline = found->second.lock()) {
                        hit = true;
                        return pipeline->program;
                    }
                }
                if (_live.size() >= _sweep_at) {
                    std::erase_if(_live, [](const auto &item) { return item.second.expired(); });
                    _sweep_at = 16 + _live.size() * 2;
                }
            }
            return build();
        });
        if (!program) return std::unexpected(program.error());
        std::scoped_lock lock{_mutex};
        auto &weak = _live[key];
        if (auto pipeline = weak.lock()) return pipeline;
        auto pipeline = wrap(std::move(*program));
        weak = pipeline;
        return pipeline;
    }
};

} // namespace runes::detail
