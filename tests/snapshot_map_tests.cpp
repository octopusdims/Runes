#include "../src/ir/snapshot_map.hpp"
#include <array>
#include <cstdint>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace {
void check(bool condition, const char *message) {
    if (!condition) throw std::runtime_error(message);
}
struct Tracked {
    static inline std::int64_t alive{};
    std::uint64_t number{};
    std::string text;
    Tracked() { ++alive; }
    Tracked(std::uint64_t n) : number(n), text(std::to_string(n)) { ++alive; }
    Tracked(const Tracked &v) : number(v.number), text(v.text) { ++alive; }
    Tracked(Tracked &&v) noexcept : number(v.number), text(std::move(v.text)) { ++alive; }
    Tracked &operator=(const Tracked &) = default;
    Tracked &operator=(Tracked &&) = default;
    ~Tracked() { --alive; }
    bool operator==(const Tracked &) const = default;
};
using Map = runes::ir::detail::SnapshotMap<Tracked>;
using Oracle = std::unordered_map<std::uint32_t, Tracked>;

void verify(const Map &map, const Oracle &oracle, const std::vector<std::uint32_t> &keys) {
    for (const auto key : keys) {
        const auto *actual = map.lookup(key);
        const auto found = oracle.find(key);
        check((actual != nullptr) == (found != oracle.end()), "presence mismatch");
        if (actual) check(*actual == found->second, "content mismatch");
    }
}
Map survivor() {
    Map outer;
    outer[0] = Tracked(4);
    outer[0xffffffffu] = Tracked(9);
    Map middle = outer;
    Map inner = middle;
    middle.clear();
    outer.erase(0xffffffffu);
    return inner;
}
void boundaries_and_lifetimes() {
    std::vector<std::uint32_t> keys{0, 1, 14, 15, 16, 17, 0xfffffffeu, 0xffffffffu};
    for (unsigned bit = 8; bit <= 28; bit += 4) {
        const auto boundary = std::uint32_t{1} << bit;
        keys.push_back(boundary - 1);
        keys.push_back(boundary);
        keys.push_back(boundary + 1);
    }
    Map original;
    Oracle expected;
    for (auto key : keys) {
        original[key] = Tracked(std::uint64_t{key} + 100);
        expected[key] = Tracked(std::uint64_t{key} + 100);
    }
    verify(original, expected, keys);

    auto same_page = original, other_page = original, high_root = original;
    const auto *stable_parent = original.lookup(0);
    same_page[1] = Tracked(700);
    other_page[16] = Tracked(800);
    high_root[0xffffffffu] = Tracked(900);
    verify(original, expected, keys);
    check(original.lookup(0) == stable_parent && stable_parent->number == 100,
          "child write invalidated unchanged owning snapshot");
    check(same_page.lookup(1)->number == 700 && same_page.lookup(16)->number == 116,
          "same-page copy changed other slots");
    check(other_page.lookup(16)->number == 800 && other_page.lookup(1)->number == 101,
          "other-page copy changed other slots");
    check(high_root.lookup(0xffffffffu)->number == 900 &&
              original.lookup(0xffffffffu)->number == std::uint64_t{0xffffffffu} + 100,
          "highest-key copy affected source");

    Map erased = original;
    for (auto key : keys) erased.erase(key);
    for (auto key : keys) check(!erased.contains(key), "erase did not remove key");
    verify(original, expected, keys);
    erased.erase(0xdeadbeefu);
    erased.clear();
    for (auto key : {0xffffffffu, 0u, 256u, 15u}) erased[key] = Tracked(key);
    check(erased.lookup(0xffffffffu)->number == 0xffffffffu && erased.lookup(0)->number == 0,
          "clear/high-low reuse failed");

    Map assigned;
    assigned[0x12345678u] = Tracked(7);
    assigned = original;
    check(!assigned.contains(0x12345678u), "assignment retained old destination key");
    verify(assigned, expected, keys);
    auto &self = assigned;
    assigned = self;
    verify(assigned, expected, keys);
    Map moved = std::move(assigned);
    verify(moved, expected, keys);
    assigned[3] = Tracked(12);
    check(assigned.lookup(3)->number == 12, "moved-from object cannot be reused");
    assigned.clear();
    moved = std::move(same_page);
    check(moved.lookup(1)->number == 700, "move assignment lost contents");
    same_page[0xffffffffu] = Tracked(17);
    check(same_page.lookup(0xffffffffu)->number == 17, "moved-from high-key reuse failed");

    auto detached = survivor();
    check(detached.lookup(0)->number == 4 && detached.lookup(0xffffffffu)->number == 9,
          "snapshot failed after all lexical ancestors were destroyed");
    Map retained = detached;
    detached.clear();
    check(retained.lookup(0)->number == 4 && retained.lookup(0xffffffffu)->number == 9,
          "clear destroyed sibling snapshot");
}
void randomized_snapshots() {
    std::array<Map, 8> maps;
    std::array<Oracle, 8> oracles;
    std::mt19937 random(73);
    const std::vector<std::uint32_t> boundaries{0,        1,         15,        16,         255,        256,
                                                4095,     4096,      65535,     65536,      0xfffff,    0x100000,
                                                0xffffff, 0x1000000, 0xfffffff, 0x10000000, 0xfffffffe, 0xffffffff};
    for (unsigned iteration = 0; iteration < 12000; ++iteration) {
        const auto target = random() % maps.size(), source = random() % maps.size();
        const auto key =
            random() % 3 ? static_cast<std::uint32_t>(random() % 4096) : boundaries[random() % boundaries.size()];
        const auto operation = random() % 8;
        if (operation == 0) {
            maps[target] = maps[source];
            oracles[target] = oracles[source];
        } else if (operation == 1) {
            maps[target].erase(key);
            oracles[target].erase(key);
        } else if (operation == 2) {
            maps[target].clear();
            oracles[target].clear();
        } else {
            const auto word = random();
            maps[target][key] = Tracked(word);
            oracles[target][key] = Tracked(word);
        }
        for (unsigned index = 0; index < maps.size(); ++index) {
            verify(maps[index], oracles[index], boundaries);
            std::vector<std::uint32_t> keys{key};
            for (const auto &[id, value] : oracles[index]) keys.push_back(id);
            verify(maps[index], oracles[index], keys);
        }
    }
}
} // namespace
int main() {
    try {
        boundaries_and_lifetimes();
        check(Tracked::alive == 0, "boundary fixture leaked elements");
        randomized_snapshots();
        check(Tracked::alive == 0, "randomized fixture leaked elements");
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
