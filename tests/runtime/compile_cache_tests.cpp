#include "core/compile_cache.hpp"

#include <barrier>
#include <iostream>
#include <stdexcept>

namespace {
using Cache = runes::detail::CompileCache<int, int, 2>;
using Result = std::expected<int, runes::Error>;

void check(bool ok, const char *message) {
    if (!ok) throw std::runtime_error{message};
}

void retry_and_eviction() {
    Cache cache;
    bool hit{};
    auto failure = cache.get(0, hit, []() -> Result { return std::unexpected(runes::Error{}); });
    check(!failure && !hit, "failed build was cached");
    bool threw = false;
    try {
        cache.get(0, hit, []() -> Result { throw std::logic_error{"failed"}; });
    } catch (const std::logic_error &) { threw = true; }
    check(threw && !hit, "failed key could not be retried");
    auto fetch = [&](int key, bool expected) {
        auto value = cache.get(key, hit, [=] { return key * 2; });
        check(value == key * 2 && hit == expected, "incorrect cache value or LRU order");
    };
    fetch(0, false);
    fetch(1, false);
    fetch(0, true);
    fetch(2, false);
    fetch(0, true);
    fetch(1, false);
}

void independent_builds() {
    Cache cache;
    std::barrier rendezvous{2};
    auto run = [&](int key) {
        bool hit{};
        auto value = cache.get(key, hit, [&] {
            rendezvous.arrive_and_wait();
            return key;
        });
        check(value == key && !hit, "unrelated builds shared a result");
    };
    auto worker = std::async(std::launch::async, run, 1);
    run(2);
    worker.get();
}
} // namespace

int main() {
    try {
        retry_and_eviction();
        independent_builds();
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
