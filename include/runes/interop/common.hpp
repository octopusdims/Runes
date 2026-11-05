#pragma once

#include <concepts>
#include <cstdint>
#include <expected>
#include <memory>
#include <runes/runtime/buffer.hpp>
#include <runes/error.hpp>

namespace runes::interop::detail {
struct InteropAccess;
struct InteropProducerState;
} // namespace runes::interop::detail

namespace runes::interop {
template <class T>
concept BufferElement = std::same_as<T, float> || std::same_as<T, std::uint32_t>;

class BufferUse {
    std::shared_ptr<runes::rhi::BufferState> _buffer;
    runes::ResourceAccess _access{runes::ResourceAccess::read};
    BufferUse(std::shared_ptr<runes::rhi::BufferState> buffer, runes::ResourceAccess access)
        : _buffer{std::move(buffer)}, _access{access} {}
    friend struct runes::interop::detail::InteropAccess;

  public:
    BufferUse() = default;
    [[nodiscard]] bool valid() const noexcept { return bool(_buffer); }
    [[nodiscard]] DeviceId device_id() const noexcept { return _buffer ? _buffer->device_id : 0; }
    [[nodiscard]] runes::ResourceAccess access() const noexcept { return _access; }
};

namespace detail {
[[nodiscard]] std::expected<BufferUse, Error> make_buffer_use(std::shared_ptr<runes::rhi::BufferState>, runes::Type,
                                                              runes::ResourceAccess);
}

template <BufferElement T>
[[nodiscard]] std::expected<BufferUse, Error> use(const Buffer<T> &buffer, runes::ResourceAccess access) {
    return detail::make_buffer_use(buffer.state(), runes::type_of<T>(), access);
}

// Shared, single-assignment terminal status. Complete only after foreign GPU
// work has physically retired, including failure. A timeout or a native timeline
// value alone is not retirement. The foreign completion owner must retain all
// resources until that point. Copies refer to the same status.
// As in the existing Runtime, process-wide allocator exhaustion is outside the
// recoverable Error contract. In particular, bad_alloc may propagate during
// terminal publication; a claimed completion must not then be retried.
class ProducerStatus {
    std::shared_ptr<runes::interop::detail::InteropProducerState> _state;
    explicit ProducerStatus(std::shared_ptr<runes::interop::detail::InteropProducerState> state)
        : _state{std::move(state)} {}
    friend struct runes::interop::detail::InteropAccess;

  public:
    ProducerStatus() = default;
    [[nodiscard]] static std::expected<ProducerStatus, Error> create();
    [[nodiscard]] bool valid() const noexcept { return bool(_state); }
    // Does not submit or wait. Completion callbacks must be short/nonblocking.
    [[nodiscard]] std::expected<void, Error> complete(std::expected<void, Error> status = {}) const;
};
} // namespace runes::interop
