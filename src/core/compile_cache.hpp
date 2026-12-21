#pragma once

#include <runes/error.hpp>
#include <algorithm>
#include <expected>
#include <future>
#include <iterator>
#include <list>
#include <mutex>
#include <type_traits>
#include <utility>

namespace runes::detail {

// A bounded LRU for successful builds. Only a miss allocates a shared state.
// Builders for distinct keys run independently. Neither the builder nor a
// waiter holds the cache lock. Keys own their snapshots, never caller spans.
template<class Key, class Value, std::size_t Capacity = 8>
class CompileCache {
    static_assert(Capacity > 0 && std::is_nothrow_copy_assignable_v<Value>);
    using Result = std::expected<Value, Error>;
    struct Entry {
        Key key;
        std::shared_future<Result> pending;
        Value value{};
    };
    std::mutex _mutex;
    std::list<Entry> _recent, _building;

  public:
    // Lookup can borrow an expensive key (e.g. frozen buffer bytes). Construct
    // the owning Key only when this caller has to build the value.
    template<class Lookup, class Build>
    Result get(const Lookup &lookup, bool &hit, Build &&build) {
        const auto matches = [&](const Entry &e) { return e.key == lookup; };
        std::unique_lock lock{_mutex};
        hit = true;
        if (auto i = std::find_if(_recent.begin(), _recent.end(), matches); i != _recent.end()) {
            _recent.splice(_recent.begin(), _recent, i);
            return i->value;
        }
        if (auto i = std::find_if(_building.begin(), _building.end(), matches); i != _building.end()) {
            auto pending = i->pending;
            lock.unlock();
            return pending.get();
        }
        hit = false;
        std::promise<Result> promise;
        auto slot = _building.insert(_building.begin(), Entry{Key(lookup), promise.get_future().share()});
        lock.unlock();

        // Publish errors to the current waiters but allow the next request
        // to retry. Retire expensive native objects outside the mutex.
        std::list<Entry> retired;
        const auto finish = [&](const Value *value) {
            std::scoped_lock publish{_mutex};
            if (!value) {
                retired.splice(retired.begin(), _building, slot);
                return;
            }
            slot->value = *value;
            slot->pending = {};
            _recent.splice(_recent.begin(), _building, slot);
            if (_recent.size() > Capacity)
                retired.splice(retired.begin(), _recent, std::prev(_recent.end()));
        };
        auto result = [&]() -> Result {
            try {
                return build();
            } catch (...) {
                finish(nullptr);
                promise.set_exception(std::current_exception());
                throw;
            }
        }();
        finish(result ? &*result : nullptr);
        promise.set_value(result);
        return result;
    }
};

} // namespace runes::detail
