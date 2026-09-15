#pragma once

#include <cstring>
#include <runes/runtime/rhi/completion.hpp>
#include <runes/math/types.hpp>

namespace runes {

template <DslPrimitive T> class Readback {
    std::shared_ptr<detail::ReadbackState> _state;
    explicit Readback(std::shared_ptr<detail::ReadbackState> state) : _state{std::move(state)} {}
    friend class CommandEncoder;

  public:
    Readback() = default;
    [[nodiscard]] bool ready() const {
        if (!_state) {
            return false;
        }
        std::scoped_lock lock{_state->mutex};
        return _state->completion && _state->completion->ready();
    }
    [[nodiscard]] std::expected<std::vector<T>, Error> wait() const {
        // This handle retains the immutable snapshot while copying to an owning result.
        auto bytes = detail::readback_result(_state);
        if (!bytes) {
            return std::unexpected(bytes.error());
        }
        std::vector<T> values(bytes->size() / sizeof(T));
        if (!bytes->empty()) {
            std::memcpy(values.data(), bytes->data(), bytes->size());
        }
        return values;
    }
};

} // namespace runes
