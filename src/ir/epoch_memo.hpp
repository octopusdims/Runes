#pragma once

#include <array>
#include <cassert>
#include <cstdint>
#include <limits>
#include <memory>
#include <type_traits>
#include <utility>
#include <vector>

namespace runes::ir::detail {

struct MemoEpochExhausted {};

// Zero is invalid. Exhaustion cannot reset the counter: live environments may
// still own every earlier epoch. Keep the check pure enough for a boundary test.
constexpr bool advance_memo_epoch(std::uint64_t &counter) noexcept {
    if (counter == std::numeric_limits<std::uint64_t>::max()) return false;
    ++counter;
    return true;
}

// One pass owns this memo. Pages never move or disappear while it is alive.
// A returned reference is borrowed only until a store to that same NodeId;
// callers must end all borrows before evaluating another environment's epoch.
template <class T> class EpochMemo {
    static_assert(std::is_nothrow_move_assignable_v<T>);
    struct Slot {
        std::uint64_t epoch{};
        T value{};
    };
    using Page = std::array<Slot, 64>;
    std::vector<std::unique_ptr<Page>> pages;

  public:
    const T *lookup(std::uint32_t id, std::uint64_t epoch) const noexcept {
        assert(epoch != 0);
        const auto page = id / 64;
        if (page >= pages.size() || !pages[page]) return nullptr;
        const auto &slot = (*pages[page])[id % 64];
        return slot.epoch == epoch ? &slot.value : nullptr;
    }
    // Construct the abstract result directly in stable memo storage. A
    // failed computation cannot publish a partial value, even to a lookup
    // using the previous environment's epoch. Filling other IDs recursively
    // is supported; the caller must not re-enter the ID currently being filled.
    template <typename Compute> const T &compute(std::uint32_t id, std::uint64_t epoch, Compute &&fill) {
        assert(epoch != 0);
        const auto page = id / 64;
        if (page >= pages.size()) pages.resize(page + 1);
        if (!pages[page]) pages[page] = std::make_unique<Page>();
        auto &slot = (*pages[page])[id % 64];
        slot.epoch = 0;
        std::forward<Compute>(fill)(slot.value);
        slot.epoch = epoch;
        return slot.value;
    }
    const T &store(std::uint32_t id, std::uint64_t epoch, T value) {
        assert(epoch != 0);
        const auto page = id / 64;
        if (page >= pages.size()) pages.resize(page + 1);
        if (!pages[page]) pages[page] = std::make_unique<Page>();
        auto &slot = (*pages[page])[id % 64];
        // Allocation and incoming-value construction have finished. Commit the
        // completed value without throwing before publishing the matching epoch.
        slot.value = std::move(value);
        slot.epoch = epoch;
        return slot.value;
    }
};

} // namespace runes::ir::detail
