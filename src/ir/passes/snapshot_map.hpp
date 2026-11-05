#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <utility>

namespace runes::ir::detail {

// Sparse, independent snapshots indexed by IR node ID. A write copies only
// its radix path and a small leaf page; lookup cost is independent of the
// number of enclosing control-flow scopes.
//
// Borrowed pointers/references are for immediate use: do not retain them across
// a mutation of this map, or modify a borrowed T& after taking a new snapshot.
template <typename T> class SnapshotMap {
    static constexpr unsigned bits = 4, size = 1u << bits, mask = size - 1;
    struct Page {
        std::array<std::optional<T>, size> values;
    };
    struct Branch {
        std::array<std::shared_ptr<Branch>, size> children;
        std::array<std::shared_ptr<Page>, size> pages;
    };
    std::shared_ptr<Branch> root;
    unsigned height{1};

    template <typename Node> static void writable(std::shared_ptr<Node> &node) {
        if (!node)
            node = std::make_shared<Node>();
        else if (node.use_count() != 1)
            node = std::make_shared<Node>(*node);
    }
    std::optional<T> &slot(std::uint32_t key) {
        while (std::uint64_t{key} >= (std::uint64_t{1} << (bits * (height + 1)))) {
            auto parent = std::make_shared<Branch>();
            parent->children[0] = std::move(root);
            root = std::move(parent);
            ++height;
        }
        auto node = &root;
        writable(*node);
        for (auto level = height; level > 1; --level) {
            node = &(*node)->children[(key >> (bits * level)) & mask];
            writable(*node);
        }
        auto &page = (*node)->pages[(key >> bits) & mask];
        writable(page);
        return page->values[key & mask];
    }

  public:
    const T *lookup(std::uint32_t key) const {
        if (!root || std::uint64_t{key} >= (std::uint64_t{1} << (bits * (height + 1)))) return nullptr;
        auto node = root.get();
        for (auto level = height; level > 1; --level) {
            node = node->children[(key >> (bits * level)) & mask].get();
            if (!node) return nullptr;
        }
        const auto &page = node->pages[(key >> bits) & mask];
        if (!page) return nullptr;
        const auto &value = page->values[key & mask];
        return value ? &*value : nullptr;
    }
    bool contains(std::uint32_t key) const { return lookup(key) != nullptr; }
    T &operator[](std::uint32_t key) {
        auto &value = slot(key);
        if (!value) value.emplace();
        return *value;
    }
    void erase(std::uint32_t key) {
        if (contains(key)) slot(key).reset();
    }
    void clear() {
        root.reset();
        height = 1;
    }
};

} // namespace runes::ir::detail
