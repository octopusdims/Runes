#include "metal_device.hpp"
#include "metal_resource.hpp"
#include <runes/interop/metal.hpp>
#include <runes/interop/access.hpp>
#include "interop/registry.hpp"

#include <algorithm>
#include <limits>
#include <unordered_map>

namespace runes::metal::detail {

namespace {
thread_local bool native_interop_callback_active = false;
struct NativeCallbackScope {
    NativeCallbackScope() noexcept { native_interop_callback_active = true; }
    ~NativeCallbackScope() { native_interop_callback_active = false; }
};
} // namespace

bool native_interop_callback_running() noexcept { return native_interop_callback_active; }

struct MetalInteropRegistry {
    struct Entry {
        std::weak_ptr<runes::rhi::BufferState> state;
        runes::Type type{};
        std::size_t count{}, byte_extent{};
        std::uint64_t storage_mode{}, hazard_mode{};
        bool imported{};
        bool automatic_heap{};
    };
    std::mutex mutex;
    std::unordered_map<std::uintptr_t, Entry> buffers;
};

std::shared_ptr<MetalInteropRegistry> MetalDevice::interop_registry() {
    const std::lock_guard lock{_interop_mutex};
    if (!_interop_registry) _interop_registry = std::make_shared<MetalInteropRegistry>();
    return _interop_registry;
}

} // namespace runes::metal::detail

namespace runes::metal::interop {
namespace backend = runes::metal::detail;
namespace detail {
struct ContextState {
    std::shared_ptr<backend::MetalDevice> device;
    std::shared_ptr<backend::MetalInteropRegistry> registry;
};
struct BufferLeaseState {
    std::shared_ptr<ContextState> context;
    std::shared_ptr<backend::MetalBuffer> buffer;
};
struct Access {
    static const std::shared_ptr<ContextState> &context(const Context &value) { return value._state; }
    static const std::shared_ptr<ContextState> &context(const NativeDeviceLease &value) { return value._state; }
    static const std::shared_ptr<ContextState> &context(const SignalLease &value) { return value._context; }
    static const std::shared_ptr<runes::rhi::Completion> &completion(const SignalLease &value) {
        return value._completion;
    }
    static Context make_context(std::shared_ptr<ContextState> value) { return Context{std::move(value)}; }
    static NativeDeviceLease make_device(std::shared_ptr<ContextState> value) {
        return NativeDeviceLease{std::move(value)};
    }
    static SignalLease make_signal(std::shared_ptr<ContextState> context,
                                   std::shared_ptr<runes::rhi::Completion> value) {
        return SignalLease{std::move(context), std::move(value)};
    }
};
} // namespace detail

namespace {
using RuntimeAccess = runes::interop::detail::InteropAccess;
using BufferUse = runes::interop::BufferUse;
using Result = std::expected<void, Error>;

auto failure(std::string message, ErrorCode code = ErrorCode::invalid_binding) {
    return std::unexpected(Error{.code = code, .message = std::move(message)});
}

bool supported_type(runes::Type type) {
    return type == runes::type_of<float>() || type == runes::type_of<std::uint32_t>();
}

bool valid_context(const std::shared_ptr<detail::ContextState> &state) {
    return state && state->device && state->registry;
}
bool same_context(const std::shared_ptr<detail::ContextState> &a, const std::shared_ptr<detail::ContextState> &b) {
    return valid_context(a) && valid_context(b) && a->device == b->device && a->registry == b->registry;
}

Result check_native_buffer(id<MTLBuffer> buffer, id<MTLDevice> device, runes::Type type, std::size_t count,
                           bool automatic_heap = false) {
    if (!buffer || ![buffer conformsToProtocol:@protocol(MTLBuffer)] || !device || buffer.device != device)
        return failure("Metal interop requires a valid buffer on the exact native device");
    if (!supported_type(type) || count > std::numeric_limits<std::uint32_t>::max() ||
        count > std::numeric_limits<std::size_t>::max() / sizeof(float))
        return failure("Metal interop requires whole FP32/u32 buffers with representable element counts");
    if (buffer.length < std::max<std::size_t>(1, count * sizeof(float)))
        return failure("Metal interop buffer is smaller than its declared logical extent");
    if (buffer.storageMode != MTLStorageModeShared && buffer.storageMode != MTLStorageModePrivate)
        return failure("Metal interop supports shared/private buffer storage only", ErrorCode::unsupported);
    const auto hazards = buffer.hazardTrackingMode;
    if (hazards != MTLHazardTrackingModeDefault && hazards != MTLHazardTrackingModeTracked)
        return failure("Metal interop requires tracked buffer hazards", ErrorCode::unsupported);
    if (buffer.heap != nil) {
        if (!automatic_heap || buffer.heap.type != MTLHeapTypeAutomatic || [buffer isAliasable] ||
            buffer.heap.device != device || buffer.heap.hazardTrackingMode != MTLHazardTrackingModeTracked)
            return failure("Metal heap import requires a retained non-aliasable tracked automatic allocation",
                           ErrorCode::unsupported);
    }
    return {};
}

Result check_buffer_state(const std::shared_ptr<backend::MetalDevice> &device,
                          const std::shared_ptr<runes::rhi::BufferState> &state) {
    const auto buffer = std::dynamic_pointer_cast<backend::MetalBuffer>(state);
    if (!device || !buffer || buffer->owner != device || buffer->device_id != device->device_id() ||
        buffer->element_size != sizeof(float) || buffer->usage != BufferUsage::ordinary)
        return failure("Metal interop buffer state does not belong to this context");
    return check_native_buffer(buffer->handle, (__bridge id<MTLDevice>)device->native_handle(), buffer->type,
                               buffer->count, buffer->interop_automatic_heap && bool(buffer->allocation_owner));
}

Result check_uses(const std::shared_ptr<backend::MetalDevice> &device, std::span<const BufferUse> uses) {
    if (!device) return failure("Metal interop context is empty");
    for (const auto &use : uses) {
        if (use.access() != runes::ResourceAccess::read && use.access() != runes::ResourceAccess::write &&
            use.access() != runes::ResourceAccess::read_write)
            return failure("Metal interop buffer access is invalid");
        if (auto checked = check_buffer_state(device, RuntimeAccess::buffer(use)); !checked) return checked;
    }
    return {};
}

// Both native compute and acquire markers obey the same fence protocol. The
// callback is absent for an acquire; resource declarations still establish its
// outgoing dependency fence without accessing any buffer bytes.
class InteropCommand final : public runes::rhi::ExtensionCommand {
  public:
    std::shared_ptr<backend::MetalDevice> device;
    std::vector<BufferUse> uses;
    std::vector<std::shared_ptr<runes::rhi::Completion>> waits;
    ComputeCallback callback;
    bool acquire{};

    std::vector<runes::rhi::ResourceUsage> resource_usages() const override {
        return RuntimeAccess::resource_usages(uses, acquire);
    }
    Result validate(DeviceId expected) const override {
        if (!device || device->device_id() != expected || (!acquire && !callback))
            return failure("Metal interop command has an invalid context/callback");
        if (auto checked = check_uses(device, uses); !checked) return checked;
        for (const auto &wait : waits) {
            if (auto checked = RuntimeAccess::validate_completion(wait, expected); !checked) return checked;
        }
        return {};
    }
    Result encode(const runes::rhi::NativeCommandContext &context) const override {
        if (backend::native_interop_callback_running())
            return failure("native interop callbacks cannot recursively encode Runes work",
                           ErrorCode::invalid_control_flow);
        if (context.backend != runes::rhi::BackendKind::metal || !context.command_buffer)
            return failure("Metal interop command requires a Metal command buffer");
        if (auto checked = validate(context.device_id); !checked) return checked;
        @autoreleasepool {
            const auto command_buffer = (__bridge id<MTLCommandBuffer>)context.command_buffer;
            if (command_buffer.device != (__bridge id<MTLDevice>)device->native_handle())
                return failure("Metal interop command buffer belongs to another native device");
            const auto encoder = [command_buffer computeCommandEncoder];
            if (!encoder) return failure("Metal interop compute encoder creation failed", ErrorCode::execution_failed);
            Result result;
            @try {
                try {
                    for (auto fence : context.wait_fences) [encoder waitForFence:(__bridge id<MTLFence>)fence];
                    for (const auto &use : uses) {
                        const auto buffer = std::static_pointer_cast<backend::MetalBuffer>(RuntimeAccess::buffer(use));
                        const auto usage = acquire || use.access() == runes::ResourceAccess::read_write
                                               ? MTLResourceUsageRead | MTLResourceUsageWrite
                                           : use.access() == runes::ResourceAccess::read ? MTLResourceUsageRead
                                                                                         : MTLResourceUsageWrite;
                        [encoder useResource:buffer->handle usage:usage];
                    }
                    if (callback) {
                        const backend::NativeCallbackScope callback_scope;
                        result = callback(ComputeContext{(__bridge void *)encoder});
                    }
                    if (result && context.signal_fence)
                        [encoder updateFence:(__bridge id<MTLFence>)context.signal_fence];
                } catch (const std::exception &error) {
                    result = failure("Metal interop compute callback threw: " + std::string{error.what()},
                                     ErrorCode::execution_failed);
                } catch (...) {
                    result = failure("Metal interop compute callback threw", ErrorCode::execution_failed);
                }
            } @catch (NSException *error) {
                result = failure("Metal interop compute encoding exception: " + backend::from_ns(error.reason),
                                 ErrorCode::execution_failed);
            } @finally {
                [encoder endEncoding];
            }
            return result;
        }
    }
};

Result check_signal(const std::shared_ptr<detail::ContextState> &context, const SignalLease &signal,
                    bool check_ready_failure) {
    if (!same_context(context, detail::Access::context(signal)))
        return failure("Metal interop signal belongs to another or empty context");
    const auto point = std::dynamic_pointer_cast<backend::MetalCompletion>(detail::Access::completion(signal));
    if (!point || !point->event || !point->value || point->device_id != context->device->device_id() ||
        (point->event.device && point->event.device != (__bridge id<MTLDevice>)context->device->native_handle()))
        return failure("Metal interop signal has an invalid native point");
    return check_ready_failure ? RuntimeAccess::validate_completion(point, context->device->device_id()) : Result{};
}
} // namespace

bool Context::valid() const noexcept { return valid_context(_state); }
DeviceId Context::device_id() const noexcept { return valid() ? _state->device->device_id() : 0; }
bool NativeDeviceLease::valid() const noexcept { return valid_context(_state); }
DeviceId NativeDeviceLease::device_id() const noexcept { return valid() ? _state->device->device_id() : 0; }
void *NativeDeviceLease::device() const noexcept { return valid() ? _state->device->native_handle() : nullptr; }

bool SignalLease::valid() const noexcept {
    const auto point = std::dynamic_pointer_cast<backend::MetalCompletion>(_completion);
    return valid_context(_context) && point && point->event && point->value &&
           point->device_id == _context->device->device_id();
}
void *SignalLease::shared_event() const noexcept {
    const auto point = std::dynamic_pointer_cast<backend::MetalCompletion>(_completion);
    return valid() ? (__bridge void *)point->event : nullptr;
}
std::uint64_t SignalLease::value() const noexcept {
    const auto point = std::dynamic_pointer_cast<backend::MetalCompletion>(_completion);
    return valid() ? point->value : 0;
}
DeviceId SignalLease::device_id() const noexcept { return valid() ? _completion->device_id : 0; }
Result SignalLease::on_complete(CompletionCallback callback) const {
    if (!valid() || !callback) return failure("Metal interop signal/callback is empty");
    _completion->on_complete(std::move(callback));
    return {};
}

std::expected<Context, Error> open(const Device &device) {
    auto native = std::dynamic_pointer_cast<backend::MetalDevice>(device.implementation());
    if (!native) return failure("Metal interop requires a Metal device", ErrorCode::unsupported);
    auto state = std::make_shared<detail::ContextState>();
    state->device = std::move(native);
    state->registry = state->device->interop_registry();
    return detail::Access::make_context(std::move(state));
}

std::expected<NativeDeviceLease, Error> native_device(const Context &context) {
    if (!context.valid()) return failure("Metal interop context is empty");
    return detail::Access::make_device(detail::Access::context(context));
}

namespace detail {
std::expected<std::shared_ptr<runes::rhi::BufferState>, Error>
import_buffer_state(const Context &context, const NativeDeviceLease &token, void *address, std::size_t count,
                    const std::shared_ptr<void> &allocation_owner, runes::Type type, HeapImportPolicy heap_policy) {
    const auto &owner = Access::context(context);
    if (!same_context(owner, Access::context(token)))
        return failure("Metal buffer import requires the exact context's native-device lease");
    if (heap_policy != HeapImportPolicy::reject && heap_policy != HeapImportPolicy::retained_automatic)
        return failure("Metal heap import policy is invalid");
    if (heap_policy == HeapImportPolicy::retained_automatic && !allocation_owner)
        return failure("Metal automatic heap import requires an allocation owner");
    @autoreleasepool {
        const id<MTLBuffer> native = (__bridge id<MTLBuffer>)address;
        const bool automatic_heap = heap_policy == HeapImportPolicy::retained_automatic;
        if (auto checked =
                check_native_buffer(native, (__bridge id<MTLDevice>)token.device(), type, count, automatic_heap);
            !checked)
            return std::unexpected(checked.error());
        auto candidate = std::make_shared<backend::MetalBuffer>();
        candidate->allocation_owner = allocation_owner;
        candidate->interop_automatic_heap = automatic_heap;
        candidate->handle = native;
        runes::rhi::initialize_resource(*candidate, {.type = type, .element_size = sizeof(float), .count = count},
                                        owner->device);
        const auto key = reinterpret_cast<std::uintptr_t>(address);
        const backend::MetalInteropRegistry::Entry descriptor{.state = candidate,
                                                              .type = type,
                                                              .count = count,
                                                              .byte_extent = native.length,
                                                              .storage_mode = std::uint64_t(native.storageMode),
                                                              .hazard_mode = std::uint64_t(native.hazardTrackingMode),
                                                              .imported = true,
                                                              .automatic_heap = automatic_heap};
        // Strong resources are declared before the lock so losing candidates
        // and owner tokens cannot run their destruction under the registry lock.
        std::shared_ptr<runes::rhi::BufferState> existing;
        const std::lock_guard lock{owner->registry->mutex};
        runes::interop::detail::prune_expired(owner->registry->buffers);
        const auto found = owner->registry->buffers.find(key);
        if (found != owner->registry->buffers.end()) {
            existing = found->second.state.lock();
            if (existing) {
                const auto &entry = found->second;
                if (!entry.imported)
                    return failure("raw import of an exported Runes buffer is forbidden; use reimport_buffer");
                if (entry.type != descriptor.type || entry.count != descriptor.count ||
                    entry.byte_extent != descriptor.byte_extent || entry.storage_mode != descriptor.storage_mode ||
                    entry.hazard_mode != descriptor.hazard_mode || entry.automatic_heap != descriptor.automatic_heap ||
                    !runes::interop::detail::same_owner(
                        std::static_pointer_cast<backend::MetalBuffer>(existing)->allocation_owner, allocation_owner))
                    return failure("Metal native buffer already has a conflicting live import descriptor/owner");
                return existing;
            }
            found->second = descriptor;
        } else {
            owner->registry->buffers.emplace(key, descriptor);
        }
        return std::shared_ptr<runes::rhi::BufferState>{std::move(candidate)};
    }
}

std::expected<std::shared_ptr<const BufferLeaseState>, Error>
export_buffer_state(const Context &context, const std::shared_ptr<runes::rhi::BufferState> &state, runes::Type type) {
    if (state && state->is_immutable()) return failure("immutable buffers cannot be exported");
    const auto &owner = Access::context(context);
    if (!valid_context(owner) || !state || !supported_type(type) || state->type != type)
        return failure("Metal buffer export has an invalid context/type");
    if (auto checked = check_buffer_state(owner->device, state); !checked) return std::unexpected(checked.error());
    auto lease = std::make_shared<BufferLeaseState>();
    lease->context = owner;
    lease->buffer = std::static_pointer_cast<backend::MetalBuffer>(state);
    const auto native = lease->buffer->handle;
    const auto key = reinterpret_cast<std::uintptr_t>((__bridge void *)native);
    const backend::MetalInteropRegistry::Entry descriptor{.state = state,
                                                          .type = type,
                                                          .count = state->count,
                                                          .byte_extent = native.length,
                                                          .storage_mode = std::uint64_t(native.storageMode),
                                                          .hazard_mode = std::uint64_t(native.hazardTrackingMode),
                                                          .imported = false};
    std::shared_ptr<runes::rhi::BufferState> existing;
    const std::lock_guard lock{owner->registry->mutex};
    runes::interop::detail::prune_expired(owner->registry->buffers);
    const auto found = owner->registry->buffers.find(key);
    if (found != owner->registry->buffers.end()) {
        existing = found->second.state.lock();
        if (existing && existing != state)
            return failure("Metal native buffer has another live canonical resource state");
        // Exporting an imported buffer keeps its imported origin/descriptor.
        if (!existing) found->second = descriptor;
    } else {
        owner->registry->buffers.emplace(key, descriptor);
    }
    return std::shared_ptr<const BufferLeaseState>{std::move(lease)};
}

std::expected<std::shared_ptr<runes::rhi::BufferState>, Error>
reimport_buffer_state(const Context &context, const std::shared_ptr<const BufferLeaseState> &lease, runes::Type type) {
    const auto &owner = Access::context(context);
    if (!lease || !same_context(owner, lease->context) || !lease->buffer || lease->buffer->type != type ||
        !supported_type(type))
        return failure("Metal buffer lease belongs to another or empty context/type");
    if (auto checked = check_buffer_state(owner->device, lease->buffer); !checked)
        return std::unexpected(checked.error());
    return std::shared_ptr<runes::rhi::BufferState>{lease->buffer};
}
void *lease_buffer(const std::shared_ptr<const BufferLeaseState> &lease) noexcept {
    return lease && lease->buffer ? (__bridge void *)lease->buffer->handle : nullptr;
}
std::size_t lease_count(const std::shared_ptr<const BufferLeaseState> &lease) noexcept {
    return lease && lease->buffer ? lease->buffer->count : 0;
}
std::size_t lease_byte_extent(const std::shared_ptr<const BufferLeaseState> &lease) noexcept {
    return lease && lease->buffer ? lease->buffer->handle.length : 0;
}
DeviceId lease_device_id(const std::shared_ptr<const BufferLeaseState> &lease) noexcept {
    return lease && lease->buffer ? lease->buffer->device_id : 0;
}
} // namespace detail

Result record_compute(const Context &context, CommandEncoder &encoder, std::span<const BufferUse> uses,
                      ComputeCallback callback) {
    const auto &owner = detail::Access::context(context);
    if (!valid_context(owner) || !callback) return failure("Metal interop requires a context and compute callback");
    auto normalized = RuntimeAccess::normalize_uses(context.device_id(), uses);
    if (!normalized) return std::unexpected(normalized.error());
    auto command = std::make_shared<InteropCommand>();
    command->device = owner->device;
    command->uses = std::move(*normalized);
    command->callback = std::move(callback);
    if (auto checked = command->validate(context.device_id()); !checked) return checked;
    return encoder.append_extension(std::move(command));
}

std::expected<SignalLease, Error> export_signal(const Context &context, const Submission &submission) {
    const auto &owner = detail::Access::context(context);
    if (!valid_context(owner)) return failure("Metal interop context is empty");
    const auto point = std::dynamic_pointer_cast<backend::MetalCompletion>(RuntimeAccess::completion(submission));
    if (!point || !point->event || !point->value || point->device_id != context.device_id() ||
        (point->event.device && point->event.device != (__bridge id<MTLDevice>)owner->device->native_handle()))
        return failure("submission is not a point on this Metal device");
    if (auto checked = RuntimeAccess::validate_completion(point, context.device_id()); !checked)
        return std::unexpected(checked.error());
    return detail::Access::make_signal(owner, point);
}

std::expected<SignalLease, Error> import_signal(const Context &context, const SignalImport &description) {
    const auto &owner = detail::Access::context(context);
    if (!same_context(owner, detail::Access::context(description.device)) || !description.terminal_status.valid() ||
        !description.shared_event || !description.value)
        return failure("Metal signal import requires an exact device lease, nonzero point and terminal status");
    @autoreleasepool {
        const id<MTLSharedEvent> event = (__bridge id<MTLSharedEvent>)description.shared_event;
        // Shared events span devices and may report nil for MTLEvent.device.
        // The authenticated device lease above establishes this submission's
        // Runes context; a nonnil native device must still match it exactly.
        if (![event conformsToProtocol:@protocol(MTLSharedEvent)] ||
            (event.device && event.device != (__bridge id<MTLDevice>)description.device.device()))
            return failure("Metal shared event has an incompatible native device");
        auto completion = std::make_shared<backend::MetalCompletion>();
        completion->device_id = context.device_id();
        completion->interop_device = owner->device;
        completion->external_owner = description.external_owner;
        completion->event = event;
        completion->value = description.value;
        completion->dependencies.reserve(description.predecessors.size() + 1);
        completion->dependencies.push_back(RuntimeAccess::completion(description.terminal_status));
        for (const auto &predecessor : description.predecessors) {
            if (auto checked = check_signal(owner, predecessor, false); !checked)
                return std::unexpected(checked.error());
            // Native point coalescing must never discard terminal dependencies.
            completion->dependencies.push_back(detail::Access::completion(predecessor));
        }
        // This only joins real terminal statuses; it never claims the native
        // event alone means success. Allocation failure follows Completion's
        // existing exception contract instead of fabricating a recoverable join.
        completion->finish({});
        return detail::Access::make_signal(owner, std::move(completion));
    }
}

Result acquire(const Context &context, CommandEncoder &encoder, std::span<const BufferUse> uses,
               std::span<const SignalLease> signals) {
    const auto &owner = detail::Access::context(context);
    if (!valid_context(owner) || signals.empty() || !RuntimeAccess::can_acquire(encoder))
        return failure("Metal acquire requires an empty open encoder, a context and at least one signal");
    auto normalized = RuntimeAccess::normalize_uses(context.device_id(), uses);
    if (!normalized) return std::unexpected(normalized.error());
    auto command = std::make_shared<InteropCommand>();
    command->device = owner->device;
    command->uses = std::move(*normalized);
    command->acquire = true;
    command->waits.reserve(signals.size());
    for (const auto &signal : signals) {
        if (auto checked = check_signal(owner, signal, true); !checked) return checked;
        command->waits.push_back(detail::Access::completion(signal));
    }
    if (auto checked = command->validate(context.device_id()); !checked) return checked;
    return RuntimeAccess::publish_acquire(encoder, context.device_id(), command, command->waits);
}
} // namespace runes::metal::interop
