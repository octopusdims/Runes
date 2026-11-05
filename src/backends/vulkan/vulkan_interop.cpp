#include "vulkan_device.hpp"
#include "vulkan_resource.hpp"
#include "vulkan_submission.hpp"
#include "vulkan_command_encoder.hpp"
#include <runes/interop/vulkan.hpp>
#include <runes/interop/access.hpp>
#include "interop/registry.hpp"

#include <algorithm>
#include <limits>

namespace runes::vulkan::detail {

// This registry belongs to DeviceImpl. Neither an entry nor its key retains a
// resource/device/allocator strongly: a Context may be destroyed and reopened
// while a live imported Buffer keeps its original canonical identity.
struct VulkanInteropRegistry {
    struct Entry {
        std::weak_ptr<VulkanBuffer> state;
        runes::Type type;
        std::size_t count{};
        VkDeviceSize extent{};
        VkBufferUsageFlags usage{};
        VkBufferCreateFlags flags{};
        VkSharingMode sharing{VK_SHARING_MODE_EXCLUSIVE};
        std::vector<std::uint32_t> families;
        std::uint32_t current_family{};
        bool exported{};
    };
    std::mutex mutex;
    std::map<VkBuffer, Entry> buffers;
};

namespace {
thread_local bool native_interop_callback_active = false;

struct CallbackScope {
    CallbackScope() {
        if (native_interop_callback_active)
            throw Failure{error("native interop callbacks cannot reenter queue or compute recording",
                                ErrorCode::invalid_control_flow)};
        native_interop_callback_active = true;
    }
    ~CallbackScope() { native_interop_callback_active = false; }
};

bool buffer_element(runes::Type type) noexcept {
    return type == runes::type_of<float>() || type == runes::type_of<std::uint32_t>();
}

std::expected<void, Error> ready_status(const std::shared_ptr<rhi::Completion> &completion) {
    if (!completion) return std::unexpected(error("native signal has no completion", ErrorCode::invalid_binding));
    if (completion->ready()) return completion->wait();
    return {};
}

std::shared_ptr<VulkanBuffer> checked_buffer(const std::shared_ptr<VulkanDevice> &device,
                                             const std::shared_ptr<rhi::BufferState> &state) {
    auto buffer = std::dynamic_pointer_cast<VulkanBuffer>(state);
    if (!buffer || !buffer->buffer || buffer->native != device->native || buffer->owner != device ||
        buffer->device_id != device->device_id() || !buffer_element(buffer->type) || buffer->element_size != 4 ||
        buffer->usage != BufferUsage::ordinary || buffer->count > std::numeric_limits<std::uint32_t>::max() ||
        buffer->count > std::numeric_limits<std::size_t>::max() / 4 ||
        buffer->allocation_size < std::max<std::size_t>(4, buffer->count * 4) ||
        buffer->allocation_size > device->native->properties.limits.maxStorageBufferRange)
        throw Failure{error("native interop requires an ordinary float/u32 buffer from the exact Vulkan device",
                            ErrorCode::invalid_binding)};
    return buffer;
}
} // namespace

bool native_interop_callback_running() noexcept { return native_interop_callback_active; }

} // namespace runes::vulkan::detail

namespace runes::vulkan::interop {
namespace backend = runes::vulkan::detail;

namespace detail {
struct ContextState {
    std::shared_ptr<backend::VulkanDevice> device;
    std::shared_ptr<backend::VulkanInteropRegistry> registry;
};
struct BufferLeaseState {
    std::shared_ptr<ContextState> context;
    std::shared_ptr<backend::VulkanBuffer> buffer;
};
struct Access {
    static const std::shared_ptr<ContextState> &state(const Context &context) noexcept { return context._state; }
    static const std::shared_ptr<ContextState> &state(const NativeDeviceLease &lease) noexcept { return lease._state; }
    static const std::shared_ptr<ContextState> &state(const SignalLease &lease) noexcept { return lease._context; }
    static const std::shared_ptr<rhi::Completion> &completion(const SignalLease &lease) noexcept {
        return lease._completion;
    }
    static Context context(std::shared_ptr<ContextState> state) { return Context{std::move(state)}; }
    static NativeDeviceLease native(std::shared_ptr<ContextState> state) { return NativeDeviceLease{std::move(state)}; }
    static SignalLease signal(std::shared_ptr<ContextState> state, std::shared_ptr<rhi::Completion> point) {
        return SignalLease{std::move(state), std::move(point)};
    }
};
} // namespace detail

namespace {
std::shared_ptr<detail::ContextState> checked_context(const Context &context) {
    auto state = detail::Access::state(context);
    if (!state || !state->device || !state->registry)
        throw backend::Failure{backend::error("empty Vulkan interop context", ErrorCode::invalid_binding)};
    return state;
}
void check_token(const detail::ContextState &context, const NativeDeviceLease &lease) {
    const auto &state = detail::Access::state(lease);
    if (!state || state->device != context.device)
        throw backend::Failure{backend::error("native device lease does not belong to this exact Vulkan device",
                                              ErrorCode::invalid_binding)};
}
std::shared_ptr<backend::VulkanCompletion> checked_signal(const detail::ContextState &context,
                                                          const SignalLease &lease) {
    const auto &state = detail::Access::state(lease);
    auto point = std::dynamic_pointer_cast<backend::VulkanCompletion>(detail::Access::completion(lease));
    if (!state || state->device != context.device || !point || point->device_id != context.device->device_id() ||
        !point->timeline || point->timeline->native != context.device->native || !point->timeline->semaphore ||
        !point->value)
        throw backend::Failure{
            backend::error("native signal does not belong to this exact Vulkan device", ErrorCode::invalid_binding)};
    return point;
}

class NativeCommand final : public rhi::ExtensionCommand {
    std::shared_ptr<backend::VulkanDevice> _device;
    std::vector<rhi::ResourceUsage> _uses;
    ComputeCallback _callback;
    std::vector<std::shared_ptr<rhi::Completion>> _waits;
    bool _acquire;

  public:
    NativeCommand(std::shared_ptr<backend::VulkanDevice> device, std::vector<rhi::ResourceUsage> uses,
                  ComputeCallback callback, std::vector<std::shared_ptr<rhi::Completion>> waits, bool acquire)
        : _device{std::move(device)}, _uses{std::move(uses)}, _callback{std::move(callback)}, _waits{std::move(waits)},
          _acquire{acquire} {}
    std::vector<rhi::ResourceUsage> resource_usages() const override { return _uses; }
    std::expected<void, Error> validate(DeviceId device) const override {
        try {
            if (!_device || device != _device->device_id() || (!_acquire && !_callback))
                throw backend::Failure{
                    backend::error("invalid Vulkan native command device or callback", ErrorCode::invalid_binding)};
            for (const auto &use : _uses) {
                (void)backend::checked_buffer(_device, std::dynamic_pointer_cast<rhi::BufferState>(use.resource));
                if (use.access != runes::ResourceAccess::read && use.access != runes::ResourceAccess::write &&
                    use.access != runes::ResourceAccess::read_write)
                    throw backend::Failure{backend::error("invalid native buffer access", ErrorCode::invalid_binding)};
            }
            for (const auto &wait : _waits)
                if (auto status = runes::interop::detail::InteropAccess::validate_completion(wait, device); !status)
                    return status;
            return {};
        } catch (const backend::Failure &failure) {
            return std::unexpected(failure.error);
        }
    }
    std::expected<void, Error> encode(const rhi::NativeCommandContext &context) const override {
        try {
            if (context.backend != rhi::BackendKind::vulkan || context.device_id != _device->device_id() ||
                !context.backend_context)
                throw backend::Failure{
                    backend::error("invalid native Vulkan encoding context", ErrorCode::invalid_binding)};
            auto &encoder = *static_cast<backend::VulkanCommandEncoder *>(context.backend_context);
            if (&encoder.native() != _device->native.get() || context.command_buffer != encoder.cb())
                throw backend::Failure{
                    backend::error("foreign native Vulkan command buffer", ErrorCode::invalid_binding)};
            for (const auto &use : _uses) {
                auto &buffer = *std::static_pointer_cast<backend::VulkanBuffer>(use.resource);
                if (_acquire)
                    encoder.acquire(buffer);
                else {
                    VkAccessFlags2 access{};
                    if (use.access != runes::ResourceAccess::write) access |= VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
                    if (use.access != runes::ResourceAccess::read) access |= VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
                    encoder.buffer(buffer, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, access);
                }
            }
            if (_acquire) return {};
            encoder.flush();
            const backend::CallbackScope scope;
            return _callback(
                {_device->native->device, encoder.cb(), _device->native->instance_api.vkGetDeviceProcAddr});
        } catch (const backend::Failure &failure) {
            return std::unexpected(failure.error);
        } catch (const std::exception &exception) {
            return std::unexpected(backend::error(std::string{"native compute callback failed: "} + exception.what()));
        } catch (...) {
            return std::unexpected(backend::error("native compute callback failed"));
        }
    }
};
} // namespace

bool Context::valid() const noexcept { return _state && _state->device; }
DeviceId Context::device_id() const noexcept { return valid() ? _state->device->device_id() : 0; }
bool NativeDeviceLease::valid() const noexcept { return _state && _state->device; }
DeviceId NativeDeviceLease::device_id() const noexcept { return valid() ? _state->device->device_id() : 0; }
VkDevice NativeDeviceLease::device() const noexcept {
    return valid() ? _state->device->native->device : VK_NULL_HANDLE;
}
VkInstance NativeDeviceLease::instance() const noexcept {
    return valid() ? _state->device->native->instance : VK_NULL_HANDLE;
}
VkPhysicalDevice NativeDeviceLease::physical_device() const noexcept {
    return valid() ? _state->device->native->physical : VK_NULL_HANDLE;
}
std::uint32_t NativeDeviceLease::queue_family() const noexcept { return valid() ? _state->device->native->family : 0; }
PFN_vkGetDeviceProcAddr NativeDeviceLease::get_device_proc_addr() const noexcept {
    return valid() ? _state->device->native->instance_api.vkGetDeviceProcAddr : nullptr;
}
PFN_vkGetInstanceProcAddr NativeDeviceLease::get_instance_proc_addr() const noexcept {
    return valid() ? vkGetInstanceProcAddr : nullptr;
}
VkPhysicalDeviceMemoryProperties NativeDeviceLease::memory_properties() const noexcept {
    VkPhysicalDeviceMemoryProperties properties{};
    if (valid()) {
        const auto &native = *_state->device->native;
        native.instance_api.vkGetPhysicalDeviceMemoryProperties(native.physical, &properties);
    }
    return properties;
}

std::expected<Context, Error> open(const Device &device) {
    try {
        auto owner = std::dynamic_pointer_cast<backend::VulkanDevice>(device.implementation());
        if (!owner)
            throw backend::Failure{
                backend::error("native Vulkan interop requires a Vulkan device", ErrorCode::unsupported)};
        auto state = std::make_shared<detail::ContextState>();
        state->device = owner;
        {
            std::lock_guard lock{owner->interop_mutex};
            if (!owner->interop_registry) owner->interop_registry = std::make_shared<backend::VulkanInteropRegistry>();
            state->registry = owner->interop_registry;
        }
        return detail::Access::context(std::move(state));
    } catch (const backend::Failure &failure) {
        return std::unexpected(failure.error);
    } catch (const std::exception &exception) {
        return std::unexpected(backend::error(exception.what()));
    }
}
std::expected<NativeDeviceLease, Error> native_device(const Context &context) {
    try {
        return detail::Access::native(checked_context(context));
    } catch (const backend::Failure &failure) {
        return std::unexpected(failure.error);
    }
}

namespace detail {
std::expected<std::shared_ptr<rhi::BufferState>, Error>
import_buffer_state(const Context &context, const NativeDeviceLease &token, VkBuffer handle, std::size_t count,
                    VkDeviceSize extent, VkBufferUsageFlags usage, VkBufferCreateFlags flags, VkSharingMode sharing,
                    std::span<const std::uint32_t> family_span, std::uint32_t current_family,
                    const std::shared_ptr<void> &owner, runes::Type type) {
    try {
        auto state = checked_context(context);
        check_token(*state, token);
        const auto &native = *state->device->native;
        const auto required = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                              VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                              (type == runes::type_of<std::uint32_t>() ? VK_BUFFER_USAGE_INDEX_BUFFER_BIT : 0);
        if (!handle || !owner || !backend::buffer_element(type) || count > std::numeric_limits<std::uint32_t>::max() ||
            count > std::numeric_limits<std::size_t>::max() / 4 || extent < std::max<std::size_t>(4, count * 4) ||
            extent > std::numeric_limits<std::size_t>::max() ||
            extent > native.properties.limits.maxStorageBufferRange || (usage & required) != required)
            throw backend::Failure{backend::error("invalid native Vulkan buffer type/count/extent/usage/owner",
                                                  ErrorCode::invalid_binding)};
        if (flags)
            throw backend::Failure{
                backend::error("native Vulkan imports require buffer creation flags == 0", ErrorCode::unsupported)};
        std::vector<std::uint32_t> families;
        if (sharing == VK_SHARING_MODE_EXCLUSIVE) {
            if (current_family != native.family)
                throw backend::Failure{backend::error("exclusive native buffer belongs to a foreign queue family",
                                                      ErrorCode::unsupported)};
        } else if (sharing == VK_SHARING_MODE_CONCURRENT) {
            if (family_span.size() < 2 || family_span.size() > native.families.size())
                throw backend::Failure{
                    backend::error("invalid concurrent native buffer queue families", ErrorCode::invalid_binding)};
            families.assign(family_span.begin(), family_span.end());
            std::sort(families.begin(), families.end());
            if (families.back() >= native.families.size() ||
                std::adjacent_find(families.begin(), families.end()) != families.end() ||
                !std::binary_search(families.begin(), families.end(), native.family))
                throw backend::Failure{
                    backend::error("concurrent native buffer does not declare valid unique queue families",
                                   ErrorCode::invalid_binding)};
            current_family = native.family; // Ignored for concurrent sharing.
        } else
            throw backend::Failure{backend::error("unknown native buffer sharing mode", ErrorCode::invalid_binding)};

        auto buffer = std::make_shared<backend::VulkanBuffer>();
        buffer->native = state->device->native;
        buffer->owns_native = false;
        buffer->external_owner = owner;
        buffer->buffer = handle;
        buffer->allocation_size = extent;
        rhi::initialize_resource(*buffer, {.type = type, .element_size = 4, .count = count}, state->device);
        backend::VulkanInteropRegistry::Entry entry{
            buffer, type, count, extent, usage, flags, sharing, std::move(families), current_family, false};
        // Keep a locked live resource outside the mutex scope so even an error
        // never invokes an allocator/resource destructor under the registry lock.
        std::shared_ptr<backend::VulkanBuffer> existing;
        {
            std::lock_guard lock{state->registry->mutex};
            const auto found = state->registry->buffers.find(handle);
            if (found != state->registry->buffers.end()) {
                existing = found->second.state.lock();
                if (existing) {
                    const auto &old = found->second;
                    if (old.exported || old.type != type || old.count != count || old.extent != extent ||
                        old.usage != usage || old.flags != flags || old.sharing != sharing ||
                        old.families != entry.families || old.current_family != current_family ||
                        !runes::interop::detail::same_owner(existing->external_owner, owner))
                        throw backend::Failure{backend::error(
                            "native buffer import conflicts with a live canonical buffer or exported Runes allocation",
                            ErrorCode::invalid_binding)};
                }
            }
            if (!existing) {
                runes::interop::detail::prune_expired(state->registry->buffers);
                state->registry->buffers.emplace(handle, std::move(entry));
            }
        }
        return existing ? std::move(existing) : std::move(buffer);
    } catch (const backend::Failure &failure) {
        return std::unexpected(failure.error);
    } catch (const std::exception &exception) {
        return std::unexpected(backend::error(exception.what()));
    }
}

std::expected<std::shared_ptr<const BufferLeaseState>, Error>
export_buffer_state(const Context &context, const std::shared_ptr<rhi::BufferState> &source, runes::Type type) {
    if (source && source->is_immutable())
        return std::unexpected(backend::error("immutable buffers cannot be exported", ErrorCode::invalid_binding));
    try {
        auto state = checked_context(context);
        auto buffer = backend::checked_buffer(state->device, source);
        if (buffer->type != type)
            throw backend::Failure{
                backend::error("native buffer export element type mismatch", ErrorCode::invalid_binding)};
        auto lease = std::make_shared<BufferLeaseState>(BufferLeaseState{state, buffer});
        std::shared_ptr<backend::VulkanBuffer> existing;
        {
            std::lock_guard lock{state->registry->mutex};
            const auto found = state->registry->buffers.find(buffer->buffer);
            if (found != state->registry->buffers.end()) existing = found->second.state.lock();
            if (existing && existing != buffer)
                throw backend::Failure{backend::error("native buffer export aliases another live canonical buffer",
                                                      ErrorCode::invalid_binding)};
            if (!existing) {
                runes::interop::detail::prune_expired(state->registry->buffers);
                backend::VulkanInteropRegistry::Entry entry;
                entry.state = buffer;
                entry.type = type;
                entry.count = buffer->count;
                entry.extent = buffer->allocation_size;
                entry.exported = true;
                state->registry->buffers.emplace(buffer->buffer, std::move(entry));
            }
        }
        return lease;
    } catch (const backend::Failure &failure) {
        return std::unexpected(failure.error);
    } catch (const std::exception &exception) {
        return std::unexpected(backend::error(exception.what()));
    }
}
std::expected<std::shared_ptr<rhi::BufferState>, Error>
reimport_buffer_state(const Context &context, const std::shared_ptr<const BufferLeaseState> &lease, runes::Type type) {
    try {
        auto state = checked_context(context);
        if (!lease || !lease->context || lease->context->device != state->device || !lease->buffer ||
            lease->buffer->type != type)
            throw backend::Failure{
                backend::error("native buffer lease device or type mismatch", ErrorCode::invalid_binding)};
        return backend::checked_buffer(state->device, lease->buffer);
    } catch (const backend::Failure &failure) {
        return std::unexpected(failure.error);
    }
}
VkBuffer lease_buffer(const std::shared_ptr<const BufferLeaseState> &lease) noexcept {
    return lease ? lease->buffer->buffer : VK_NULL_HANDLE;
}
std::size_t lease_count(const std::shared_ptr<const BufferLeaseState> &lease) noexcept {
    return lease ? lease->buffer->count : 0;
}
VkDeviceSize lease_byte_extent(const std::shared_ptr<const BufferLeaseState> &lease) noexcept {
    return lease ? lease->buffer->allocation_size : 0;
}
DeviceId lease_device_id(const std::shared_ptr<const BufferLeaseState> &lease) noexcept {
    return lease ? lease->buffer->device_id : 0;
}
} // namespace detail

bool SignalLease::valid() const noexcept { return _context && _completion; }
VkSemaphore SignalLease::semaphore() const noexcept {
    const auto point = std::dynamic_pointer_cast<backend::VulkanCompletion>(_completion);
    return point && point->timeline ? point->timeline->semaphore : VK_NULL_HANDLE;
}
std::uint64_t SignalLease::value() const noexcept {
    const auto point = std::dynamic_pointer_cast<backend::VulkanCompletion>(_completion);
    return point ? point->value : 0;
}
DeviceId SignalLease::device_id() const noexcept { return _completion ? _completion->device_id : 0; }
std::expected<void, Error> SignalLease::on_complete(CompletionCallback callback) const {
    if (!valid() || !callback)
        return std::unexpected(backend::error("signal completion callback requires a valid signal and callback",
                                              ErrorCode::invalid_binding));
    _completion->on_complete(std::move(callback));
    return {};
}

std::expected<SignalLease, Error> export_signal(const Context &context, const Submission &submission) {
    try {
        auto state = checked_context(context);
        auto point = std::dynamic_pointer_cast<backend::VulkanCompletion>(
            runes::interop::detail::InteropAccess::completion(submission));
        if (!point || point->device_id != state->device->device_id() || !point->timeline ||
            point->timeline->native != state->device->native || !point->timeline->semaphore || !point->value)
            throw backend::Failure{
                backend::error("submission is not a native point from this Vulkan device", ErrorCode::invalid_binding)};
        if (auto status = backend::ready_status(point); !status) return std::unexpected(status.error());
        return detail::Access::signal(std::move(state), std::move(point));
    } catch (const backend::Failure &failure) {
        return std::unexpected(failure.error);
    }
}
std::expected<SignalLease, Error> import_signal(const Context &context, const SignalImport &input) {
    try {
        auto state = checked_context(context);
        check_token(*state, input.device);
        auto terminal = runes::interop::detail::InteropAccess::completion(input.terminal_status);
        if (!input.semaphore || !input.value || !input.external_owner || !terminal)
            throw backend::Failure{
                backend::error("native signal import requires a timeline point, owner and terminal status",
                               ErrorCode::invalid_binding)};
        std::vector<std::shared_ptr<rhi::Completion>> dependencies;
        dependencies.reserve(1 + input.predecessors.size());
        dependencies.push_back(std::move(terminal));
        for (const auto &predecessor : input.predecessors) dependencies.push_back(checked_signal(*state, predecessor));
        auto timeline = std::make_shared<backend::Timeline>();
        timeline->native = state->device->native;
        timeline->owns_native = false;
        timeline->external_owner = input.external_owner;
        timeline->semaphore = input.semaphore;
        auto point = std::make_shared<backend::VulkanCompletion>();
        point->device_id = state->device->device_id();
        point->timeline = std::move(timeline);
        point->value = input.value;
        point->dependencies = std::move(dependencies);
        // A native value alone is not success. Keep every predecessor status,
        // including distinct statuses referring to the same semaphore/value.
        point->finish({});
        return detail::Access::signal(std::move(state), std::move(point));
    } catch (const backend::Failure &failure) {
        return std::unexpected(failure.error);
    }
    // Allocation failures in the existing Completion join are not advertised as
    // a recoverable transaction after callbacks may already have been installed.
}

std::expected<void, Error> record_compute(const Context &context, CommandEncoder &encoder,
                                          std::span<const runes::interop::BufferUse> uses, ComputeCallback callback) {
    try {
        auto state = checked_context(context);
        if (!callback)
            throw backend::Failure{backend::error("native compute callback is empty", ErrorCode::invalid_binding)};
        auto normalized = runes::interop::detail::InteropAccess::normalize_uses(state->device->device_id(), uses);
        if (!normalized) return std::unexpected(normalized.error());
        for (const auto &use : *normalized)
            (void)backend::checked_buffer(state->device, runes::interop::detail::InteropAccess::buffer(use));
        auto command = std::make_shared<NativeCommand>(
            state->device, runes::interop::detail::InteropAccess::resource_usages(*normalized), std::move(callback),
            std::vector<std::shared_ptr<rhi::Completion>>{}, false);
        return encoder.append_extension(std::move(command));
    } catch (const backend::Failure &failure) {
        return std::unexpected(failure.error);
    } catch (const std::exception &exception) {
        return std::unexpected(backend::error(exception.what()));
    }
}
std::expected<void, Error> acquire(const Context &context, CommandEncoder &encoder,
                                   std::span<const runes::interop::BufferUse> uses,
                                   std::span<const SignalLease> signals) {
    try {
        auto state = checked_context(context);
        if (signals.empty() || !runes::interop::detail::InteropAccess::can_acquire(encoder))
            throw backend::Failure{backend::error("native acquire requires signals and an empty unfinished encoder",
                                                  ErrorCode::invalid_binding)};
        auto normalized = runes::interop::detail::InteropAccess::normalize_uses(state->device->device_id(), uses);
        if (!normalized) return std::unexpected(normalized.error());
        for (const auto &use : *normalized)
            (void)backend::checked_buffer(state->device, runes::interop::detail::InteropAccess::buffer(use));
        std::vector<std::shared_ptr<rhi::Completion>> waits;
        waits.reserve(signals.size());
        for (const auto &signal : signals) {
            auto point = checked_signal(*state, signal);
            if (auto status = backend::ready_status(point); !status) return std::unexpected(status.error());
            waits.push_back(std::move(point));
        }
        auto command = std::make_shared<NativeCommand>(
            state->device, runes::interop::detail::InteropAccess::resource_usages(*normalized, true), ComputeCallback{},
            waits, true);
        return runes::interop::detail::InteropAccess::publish_acquire(encoder, state->device->device_id(),
                                                                      std::move(command), waits);
    } catch (const backend::Failure &failure) {
        return std::unexpected(failure.error);
    } catch (const std::exception &exception) {
        return std::unexpected(backend::error(exception.what()));
    }
}
std::expected<void, Error> with_native_queue(const Context &context,
                                             const std::function<VkResult(const QueueContext &)> &submission) {
    try {
        auto state = checked_context(context);
        if (!submission)
            throw backend::Failure{backend::error("native queue callback is empty", ErrorCode::invalid_binding)};
        const backend::CallbackScope scope;
        auto &native = *state->device->native;
        std::lock_guard lock{native.submit_mutex};
        if (native.lost.load()) throw backend::Failure{backend::error("Vulkan device is lost")};
        const auto result = submission(
            {native.device, native.queues[native.family], native.family, native.instance_api.vkGetDeviceProcAddr});
        if (result == VK_ERROR_DEVICE_LOST) native.lost = true;
        backend::check(result, "external Vulkan queue submission");
        return {};
    } catch (const backend::Failure &failure) {
        return std::unexpected(failure.error);
    } catch (const std::exception &exception) {
        return std::unexpected(backend::error(std::string{"native queue callback failed: "} + exception.what()));
    } catch (...) {
        return std::unexpected(backend::error("native queue callback failed"));
    }
}
} // namespace runes::vulkan::interop
