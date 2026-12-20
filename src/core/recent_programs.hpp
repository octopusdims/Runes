#pragma once

#include <algorithm>
#include <cstddef>
#include <list>
#include <utility>

namespace runes::detail {

// Small, device-local LRU. The backend holds its compiler lock. Only native
// artifacts belong here: retaining PipelineImpl would keep the device alive.
template<typename Key, typename Program, std::size_t Capacity = 8>
class RecentPrograms {
    std::list<std::pair<Key, Program>> _items;

  public:
    Program *find(const Key &key) {
        auto it = std::find_if(_items.begin(), _items.end(), [&](const auto &p) { return p.first == key; });
        if (it == _items.end()) return nullptr;
        _items.splice(_items.begin(), _items, it);
        return &it->second;
    }
    void insert(Key key, Program program) {
        if (auto *existing = find(key)) {
            *existing = std::move(program);
            return;
        }
        _items.emplace_front(std::move(key), std::move(program));
        if (_items.size() > Capacity) _items.pop_back();
    }
};

} // namespace runes::detail
