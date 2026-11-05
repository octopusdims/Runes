#pragma once

#include <functional>
#include <span>
#include <vector>
#include <runes/interop/common.hpp>
#include <runes/interop/detail/access.hpp>
#include <runes/runtime/device.hpp>

// Native addresses below are borrowed Objective-C protocol objects. This header
// remains valid in plain C++; Objective-C++ callers use __bridge void*.
namespace runes::metal::interop {
namespace detail {
struct Access;
struct ContextState;
struct BufferLeaseState;
struct LeaseAccess;
}

class Context {
    std::shared_ptr<detail::ContextState> _state;
    explicit Context(std::shared_ptr<detail::ContextState> state) : _state{std::move(state)} {}
    friend struct detail::Access;
public:
    Context() = default;
    [[nodiscard]] bool valid() const noexcept;
    [[nodiscard]] DeviceId device_id() const noexcept;
};

class NativeDeviceLease {
    std::shared_ptr<detail::ContextState> _state;
    explicit NativeDeviceLease(std::shared_ptr<detail::ContextState> state) : _state{std::move(state)} {}
    friend struct detail::Access;
public:
    NativeDeviceLease() = default;
    [[nodiscard]] bool valid() const noexcept;
    [[nodiscard]] DeviceId device_id() const noexcept;
    // id<MTLDevice>; null for an empty lease. Retain this lease during native use.
    [[nodiscard]] void* device() const noexcept;
};

template<runes::interop::BufferElement T> class BufferLease;
// Explicit allocator contract: retain the allocation owner for the full lease,
// never make the resource aliasable, and use tracked automatic heaps only.
enum class HeapImportPolicy : std::uint8_t { reject, retained_automatic };
namespace detail {
[[nodiscard]] std::expected<std::shared_ptr<runes::detail::BufferState>, Error>
import_buffer_state(const Context &, const NativeDeviceLease &, void *, std::size_t,
                    const std::shared_ptr<void> &allocation_owner, runes::Type, HeapImportPolicy);
[[nodiscard]] std::expected<std::shared_ptr<const BufferLeaseState>, Error>
export_buffer_state(const Context &, const std::shared_ptr<runes::detail::BufferState> &, runes::Type);
[[nodiscard]] std::expected<std::shared_ptr<runes::detail::BufferState>, Error>
reimport_buffer_state(const Context &, const std::shared_ptr<const BufferLeaseState> &, runes::Type);
[[nodiscard]] void* lease_buffer(const std::shared_ptr<const BufferLeaseState>&) noexcept;
[[nodiscard]] std::size_t lease_count(const std::shared_ptr<const BufferLeaseState>&) noexcept;
[[nodiscard]] std::size_t lease_byte_extent(const std::shared_ptr<const BufferLeaseState>&) noexcept;
[[nodiscard]] DeviceId lease_device_id(const std::shared_ptr<const BufferLeaseState>&) noexcept;
}

template<runes::interop::BufferElement T>
struct BufferImport {
    NativeDeviceLease device;
    void* buffer{}; // id<MTLBuffer>, retained strongly by successful import.
    std::size_t count{};
    std::shared_ptr<void> allocation_owner; // Optional extra allocator owner.
    HeapImportPolicy heap_policy{HeapImportPolicy::reject};
};

template<runes::interop::BufferElement T>
class BufferLease {
    std::shared_ptr<const detail::BufferLeaseState> _state;
    explicit BufferLease(std::shared_ptr<const detail::BufferLeaseState> state) : _state{std::move(state)} {}
    friend struct detail::LeaseAccess;
public:
    BufferLease() = default;
    [[nodiscard]] bool valid() const noexcept { return bool(_state); }
    [[nodiscard]] void* buffer() const noexcept { return detail::lease_buffer(_state); } // id<MTLBuffer>
    [[nodiscard]] std::size_t count() const noexcept { return detail::lease_count(_state); }
    [[nodiscard]] std::size_t byte_extent() const noexcept { return detail::lease_byte_extent(_state); }
    [[nodiscard]] DeviceId device_id() const noexcept { return detail::lease_device_id(_state); }
};

namespace detail {
struct LeaseAccess {
    template<runes::interop::BufferElement T>
    static std::expected<BufferLease<T>, Error> export_(const Context& context, const Buffer<T>& buffer) {
        auto state = export_buffer_state(context, buffer.state(), runes::type_of<T>());
        if (!state) return std::unexpected(state.error());
        return BufferLease<T>{std::move(*state)};
    }
    template<runes::interop::BufferElement T>
    static std::expected<Buffer<T>, Error> reimport_(const Context& context, const BufferLease<T>& lease) {
        auto state = reimport_buffer_state(context, lease._state, runes::type_of<T>());
        if (!state) return std::unexpected(state.error());
        return runes::detail::InteropAccess::wrap_buffer<T>(std::move(*state));
    }
};
}

class SignalLease {
    std::shared_ptr<detail::ContextState> _context;
    std::shared_ptr<runes::detail::Completion> _completion;
    SignalLease(std::shared_ptr<detail::ContextState> context,
                std::shared_ptr<runes::detail::Completion> completion)
        : _context{std::move(context)}, _completion{std::move(completion)} {}
    friend struct detail::Access;
public:
    SignalLease() = default;
    [[nodiscard]] bool valid() const noexcept;
    [[nodiscard]] void* shared_event() const noexcept; // id<MTLSharedEvent>; never modify Runes-owned events.
    [[nodiscard]] std::uint64_t value() const noexcept;
    [[nodiscard]] DeviceId device_id() const noexcept;
    [[nodiscard]] std::expected<void, Error> on_complete(CompletionCallback) const;
};

struct SignalImport {
    NativeDeviceLease device;
    void* shared_event{}; // id<MTLSharedEvent>, retained strongly by import.
    std::uint64_t value{};
    runes::interop::ProducerStatus terminal_status;
    std::shared_ptr<void> external_owner;
    std::vector<SignalLease> predecessors;
};

struct ComputeContext { void* encoder{}; }; // Borrowed id<MTLComputeCommandEncoder>.
using ComputeCallback = std::function<std::expected<void, Error>(const ComputeContext&)>;

[[nodiscard]] std::expected<Context, Error> open(const Device&);
[[nodiscard]] std::expected<NativeDeviceLease, Error> native_device(const Context&);
template<runes::interop::BufferElement T>
[[nodiscard]] std::expected<Buffer<T>, Error> import_buffer(const Context& context, const BufferImport<T>& desc) {
    auto state = detail::import_buffer_state(context, desc.device, desc.buffer, desc.count, desc.allocation_owner,
                                             runes::type_of<T>(), desc.heap_policy);
    if (!state) return std::unexpected(state.error());
    return runes::detail::InteropAccess::wrap_buffer<T>(std::move(*state));
}
template<runes::interop::BufferElement T>
[[nodiscard]] std::expected<BufferLease<T>, Error> export_buffer(const Context& context, const Buffer<T>& buffer) {
    return detail::LeaseAccess::export_(context, buffer);
}
template<runes::interop::BufferElement T>
[[nodiscard]] std::expected<Buffer<T>, Error> reimport_buffer(const Context& context, const BufferLease<T>& lease) {
    return detail::LeaseAccess::reimport_(context, lease);
}
// Submission-time compute encoding only. Declare every buffer and retain native
// owners in the callback. Do not end/submit/wait or access undeclared resources.
[[nodiscard]] std::expected<void, Error>
record_compute(const Context&, CommandEncoder&, std::span<const runes::interop::BufferUse>, ComputeCallback);
[[nodiscard]] std::expected<SignalLease, Error> export_signal(const Context&, const Submission&);
[[nodiscard]] std::expected<SignalLease, Error> import_signal(const Context&, const SignalImport&);
// One initial call on an empty encoder. Signals must cover all prior external
// accesses; native ordering and all predecessor terminal statuses are required.
[[nodiscard]] std::expected<void, Error>
acquire(const Context&, CommandEncoder&, std::span<const runes::interop::BufferUse>, std::span<const SignalLease>);
} // namespace runes::metal::interop
