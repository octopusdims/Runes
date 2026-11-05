#include "ir/passes/epoch_memo.hpp"
#include <array>
#include <iostream>
#include <stdexcept>

namespace {
using namespace runes::ir::detail;

constexpr bool epoch_boundary() {
    auto counter = std::numeric_limits<std::uint64_t>::max() - 1;
    return advance_memo_epoch(counter) && counter == std::numeric_limits<std::uint64_t>::max() &&
           !advance_memo_epoch(counter) && counter == std::numeric_limits<std::uint64_t>::max();
}
static_assert(epoch_boundary());

void check(bool condition, const char *message) {
    if (!condition) throw std::runtime_error(message);
}
using Domain = std::vector<std::uint32_t>;
struct Fact {
    std::array<std::uint32_t, 4> words{};
    std::shared_ptr<const Domain> domain;
};

void pages_and_epochs() {
    EpochMemo<Fact> memo;
    std::uint64_t epoch = 0;
    check(advance_memo_epoch(epoch), "first epoch unavailable");
    const auto parent = epoch;
    check(advance_memo_epoch(epoch), "second epoch unavailable");
    const auto child = epoch;
    check(!memo.lookup(1, parent), "empty memo hit");
    Fact original{{1, 2, 3, 4}, std::make_shared<const Domain>(Domain{5, 9, 17})};
    {
        const auto &borrowed = memo.store(1, parent, original);
        const auto *address = &borrowed;
        for (auto id : {0u, 2u, 63u, 64u, 65u, 4096u, 65535u}) memo.store(id, parent, Fact{});
        check(memo.lookup(1, parent) == address && borrowed.words == original.words &&
                  *borrowed.domain == *original.domain,
              "growing the page directory changed a borrowed fact");
    }
    check(!memo.lookup(1, child), "new epoch reused an old fact");
    const Fact changed{{8, 7, 6, 5}, {}};
    memo.store(1, child, changed);
    check(!memo.lookup(1, parent) && memo.lookup(1, child)->words == changed.words,
          "child overwrite left the parent tag valid");
    memo.store(1, parent, original);
    check(!memo.lookup(1, child) && memo.lookup(1, parent)->words == original.words,
          "parent recomputation reused a child fact");
    check(!memo.lookup(62, parent), "unpopulated slot inherited its neighbor's epoch");
}

void domain_lifetime() {
    std::weak_ptr<const Domain> stored, unwound;
    {
        EpochMemo<Fact> memo;
        {
            auto domain = std::make_shared<const Domain>(Domain{2, 4, 8});
            stored = domain;
            memo.store(0, 1, Fact{{}, std::move(domain)});
        }
        check(!stored.expired() && *memo.lookup(0, 1)->domain == Domain({2, 4, 8}),
              "memo did not own a domain after source destruction");
        memo.store(0, 2, Fact{});
        check(stored.expired(), "overwriting a slot retained its old domain");
        auto domain = std::make_shared<const Domain>(Domain{16});
        stored = domain;
        memo.store(0, 3, Fact{{}, std::move(domain)});
    }
    check(stored.expired(), "pass destruction retained a memo domain");
    try {
        EpochMemo<Fact> memo;
        auto domain = std::make_shared<const Domain>(Domain{32});
        unwound = domain;
        memo.store(0, 1, Fact{{}, std::move(domain)});
        auto exhausted = std::numeric_limits<std::uint64_t>::max();
        if (!advance_memo_epoch(exhausted)) throw MemoEpochExhausted{};
        check(false, "exhausted epoch was reused");
    } catch (const MemoEpochExhausted &) {
    }
    check(unwound.expired(), "exception unwinding retained a memo domain");
}
struct DeliberateFailure {};
void publication_and_growth() {
    EpochMemo<Fact> memo;
    memo.store(7, 1, Fact{{1, 2, 3, 4}, {}});
    const auto &unchanged = memo.store(8, 1, Fact{{9, 8, 7, 6}, {}});
    const auto *address = &unchanged;
    const auto &result = memo.compute(7, 2, [&](Fact &slot) {
        check(!memo.lookup(7, 1) && !memo.lookup(7, 2), "incomplete value has an epoch");
        slot.words = {11, 12, 13, 14};
        for (unsigned id : {64u, 4096u, 65535u, 1048576u}) {
            memo.compute(id, 3, [&](Fact &child) { child.words = {id, id + 1, id + 2, id + 3}; });
            check(!memo.lookup(7, 2), "nested computation published its caller");
        }
        slot.domain = std::make_shared<const Domain>(Domain{17, 29});
        check(memo.lookup(8, 1) == address && unchanged.words[0] == 9, "page growth invalidated another borrow");
    });
    check(memo.lookup(7, 2) == &result && !memo.lookup(7, 1), "publication kept the old epoch");
    check(result.words == std::array<unsigned, 4>{11, 12, 13, 14} && *result.domain == Domain{17, 29},
          "nested page allocation changed the in-place result");
}
void throwing_fill_and_recovery() {
    std::weak_ptr<const Domain> interrupted, final;
    {
        EpochMemo<Fact> memo;
        memo.store(12, 4, Fact{{4, 4, 4, 4}, {}});
        try {
            memo.compute(12, 5, [&](Fact &slot) {
                slot.words[0] = 999;
                slot.domain = std::make_shared<const Domain>(Domain{99});
                interrupted = slot.domain;
                throw DeliberateFailure{};
            });
            check(false, "fill exception was swallowed");
        } catch (const DeliberateFailure &) {
        }
        check(!memo.lookup(12, 4) && !memo.lookup(12, 5), "throwing fill published old or partial facts");
        const auto &recovered = memo.compute(12, 4, [&](Fact &slot) {
            slot = Fact{{7, 6, 5, 4}, std::make_shared<const Domain>(Domain{3, 7})};
            final = slot.domain;
        });
        check(interrupted.expired(), "recovery retained interrupted ownership");
        check(recovered.words[0] == 7 && memo.lookup(12, 4) == &recovered && !memo.lookup(12, 5),
              "recomputing the prior environment used partial facts");
    }
    check(final.expired(), "memo teardown leaked the computed value");
}
} // namespace

int main() {
    try {
        pages_and_epochs();
        domain_lifetime();
        publication_and_growth();
        throwing_fill_and_recovery();
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
