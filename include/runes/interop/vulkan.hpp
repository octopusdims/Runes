#pragma once

#include <vulkan/vulkan_core.h>
#include <functional>
#include <span>
#include <vector>
#include <runes/interop/common.hpp>
#include <runes/interop/detail/access.hpp>
#include <runes/runtime/device.hpp>

// Opt-in header: ordinary Runtime headers do not include the Vulkan SDK.
namespace runes::vulkan::interop {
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
    // Empty inspection methods return null/zero. Retain the lease during use.
    [[nodiscard]] VkDevice device() const noexcept;
    [[nodiscard]] VkInstance instance() const noexcept;
    [[nodiscard]] VkPhysicalDevice physical_device() const noexcept;
    [[nodiscard]] std::uint32_t queue_family() const noexcept;
    [[nodiscard]] PFN_vkGetDeviceProcAddr get_device_proc_addr() const noexcept;
    [[nodiscard]] PFN_vkGetInstanceProcAddr get_instance_proc_addr() const noexcept;
    [[nodiscard]] VkPhysicalDeviceMemoryProperties memory_properties() const noexcept;
};

template<runes::interop::BufferElement T> class BufferLease;
namespace detail {
[[nodiscard]] std::expected<std::shared_ptr<runes::detail::BufferState>, Error>
import_buffer_state(const Context&, const NativeDeviceLease&, VkBuffer, std::size_t,
                    VkDeviceSize, VkBufferUsageFlags, VkBufferCreateFlags, VkSharingMode,
                    std::span<const std::uint32_t> queue_families, std::uint32_t current_family,
                    const std::shared_ptr<void>& allocation_owner, ir::Type);
[[nodiscard]] std::expected<std::shared_ptr<const BufferLeaseState>, Error>
export_buffer_state(const Context&, const std::shared_ptr<runes::detail::BufferState>&, ir::Type);
[[nodiscard]] std::expected<std::shared_ptr<runes::detail::BufferState>, Error>
reimport_buffer_state(const Context&, const std::shared_ptr<const BufferLeaseState>&, ir::Type);
[[nodiscard]] VkBuffer lease_buffer(const std::shared_ptr<const BufferLeaseState>&) noexcept;
[[nodiscard]] std::size_t lease_count(const std::shared_ptr<const BufferLeaseState>&) noexcept;
[[nodiscard]] VkDeviceSize lease_byte_extent(const std::shared_ptr<const BufferLeaseState>&) noexcept;
[[nodiscard]] DeviceId lease_device_id(const std::shared_ptr<const BufferLeaseState>&) noexcept;
}

template<runes::interop::BufferElement T>
struct BufferImport {
    NativeDeviceLease device;
    VkBuffer buffer{};
    std::size_t count{};
    VkDeviceSize byte_extent{}; // VkBufferCreateInfo::size, not memory block size.
    VkBufferUsageFlags usage{};
    VkBufferCreateFlags flags{};
    VkSharingMode sharing{VK_SHARING_MODE_EXCLUSIVE};
    std::vector<std::uint32_t> queue_families;
    std::uint32_t current_family{};
    std::shared_ptr<void> allocation_owner; // Required: buffer + bound memory + device.
};

template<runes::interop::BufferElement T>
class BufferLease {
    std::shared_ptr<const detail::BufferLeaseState> _state;
    explicit BufferLease(std::shared_ptr<const detail::BufferLeaseState> state) : _state{std::move(state)} {}
    friend struct detail::LeaseAccess;
public:
    BufferLease() = default;
    [[nodiscard]] bool valid() const noexcept { return bool(_state); }
    [[nodiscard]] VkBuffer buffer() const noexcept { return detail::lease_buffer(_state); }
    [[nodiscard]] std::size_t count() const noexcept { return detail::lease_count(_state); }
    [[nodiscard]] VkDeviceSize byte_extent() const noexcept { return detail::lease_byte_extent(_state); }
    [[nodiscard]] DeviceId device_id() const noexcept { return detail::lease_device_id(_state); }
};

namespace detail {
struct LeaseAccess {
    template<runes::interop::BufferElement T>
    static std::expected<BufferLease<T>, Error> export_(const Context& context, const Buffer<T>& buffer) {
        auto state = export_buffer_state(context, buffer.state(), ir::type_of<T>());
        if (!state) return std::unexpected(state.error());
        return BufferLease<T>{std::move(*state)};
    }
    template<runes::interop::BufferElement T>
    static std::expected<Buffer<T>, Error> reimport_(const Context& context, const BufferLease<T>& lease) {
        auto state = reimport_buffer_state(context, lease._state, ir::type_of<T>());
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
    [[nodiscard]] VkSemaphore semaphore() const noexcept; // Never signal/reset/destroy a Runes-owned timeline.
    [[nodiscard]] std::uint64_t value() const noexcept;
    [[nodiscard]] DeviceId device_id() const noexcept;
    [[nodiscard]] std::expected<void, Error> on_complete(CompletionCallback) const;
};

struct SignalImport {
    NativeDeviceLease device;
    VkSemaphore semaphore{}; // Already-created timeline semaphore.
    std::uint64_t value{};
    runes::interop::ProducerStatus terminal_status;
    std::shared_ptr<void> external_owner; // Required: semaphore + device.
    std::vector<SignalLease> predecessors;
};

struct ComputeContext {
    VkDevice device{};
    VkCommandBuffer command_buffer{};
    PFN_vkGetDeviceProcAddr get_device_proc_addr{};
};
using ComputeCallback = std::function<std::expected<void, Error>(const ComputeContext&)>;

[[nodiscard]] std::expected<Context, Error> open(const Device&);
[[nodiscard]] std::expected<NativeDeviceLease, Error> native_device(const Context&);
template<runes::interop::BufferElement T>
[[nodiscard]] std::expected<Buffer<T>, Error> import_buffer(const Context& context, const BufferImport<T>& desc) {
    auto state = detail::import_buffer_state(context, desc.device, desc.buffer, desc.count,
                                             desc.byte_extent, desc.usage, desc.flags, desc.sharing,
                                             desc.queue_families, desc.current_family,
                                             desc.allocation_owner, ir::type_of<T>());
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
struct QueueContext {
    VkDevice device{};
    VkQueue queue{};
    std::uint32_t family{};
    PFN_vkGetDeviceProcAddr get_device_proc_addr{};
};
// Holds the same native submission mutex as Runes. Make one prompt native
// submission call, do not wait/reenter Runes or retain/use the queue afterward.
// Stage all foreign owners before submission and retain them until retirement.
[[nodiscard]] std::expected<void, Error>
with_native_queue(const Context&, const std::function<VkResult(const QueueContext&)>& one_submission);
} // namespace runes::vulkan::interop
