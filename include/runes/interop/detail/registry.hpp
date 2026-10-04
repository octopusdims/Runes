#pragma once

#include <memory>

namespace runes::interop::detail {
// Backend registries retain only weak BufferState references and primitive
// descriptors. Compare allocator ownership against the locked live state's
// strong external owner. Even a weak owner control block can retain a custom
// deleter capturing Device, so it must not be stored in the registry.
template<class A, class B>
[[nodiscard]] bool same_owner(const A& a, const B& b) noexcept {
    return !a.owner_before(b) && !b.owner_before(a);
}

// Call only inside an interop registry operation, under its mutex. Entries must
// expose `state` as weak_ptr<BufferState>; no native resource destruction occurs.
template<class Map>
void prune_expired(Map& entries) {
    for (auto it = entries.begin(); it != entries.end();) {
        if (it->second.state.expired()) it = entries.erase(it);
        else ++it;
    }
}
} // namespace runes::interop::detail
