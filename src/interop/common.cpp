#include <runes/interop/access.hpp>
#include <runes/runtime/rhi/device_interface.hpp>

#include <algorithm>
#include <atomic>
#include <limits>
#include <type_traits>

namespace runes::interop::detail {
struct InteropProducerState {
    std::shared_ptr<rhi::Completion> completion{std::make_shared<rhi::Completion>()};
    std::atomic_bool claimed{false};
};

namespace {
Error invalid(std::string message) { return {.code = ErrorCode::invalid_binding, .message = std::move(message)}; }
bool valid_access(runes::ResourceAccess access) noexcept {
    return access == runes::ResourceAccess::read || access == runes::ResourceAccess::write ||
           access == runes::ResourceAccess::read_write;
}
} // namespace

std::expected<interop::BufferUse, Error> InteropAccess::make_use(std::shared_ptr<rhi::BufferState> state,
                                                                 runes::Type type, runes::ResourceAccess access) {
    // A native lease exposes a mutable address even when declared as a read.
    if (state && state->is_immutable())
        return std::unexpected(invalid("immutable buffers cannot be exposed through native interop"));
    if (!valid_access(access)) return std::unexpected(invalid("native interop requires a valid buffer access"));
    if (!state || !state->owner || state->device_id == 0 || state->device_id != state->owner->device_id())
        return std::unexpected(invalid("native interop requires a valid retained buffer device"));
    if ((type != runes::type_of<float>() && type != runes::type_of<std::uint32_t>()) || state->type != type ||
        state->element_size != 4 || state->count > std::numeric_limits<std::uint32_t>::max() ||
        state->count > std::numeric_limits<std::size_t>::max() / 4)
        return std::unexpected(invalid("native interop buffer descriptor must be whole scalar float/u32 storage"));
    return interop::BufferUse{std::move(state), access};
}

std::expected<std::vector<interop::BufferUse>, Error>
InteropAccess::normalize_uses(DeviceId device, std::span<const interop::BufferUse> uses) {
    if (device == 0) return std::unexpected(invalid("native interop requires a valid device"));
    std::vector<interop::BufferUse> result;
    result.reserve(uses.size());
    for (const auto &use : uses) {
        if (!use._buffer || use._buffer->device_id != device)
            return std::unexpected(invalid("native interop buffer belongs to a different device"));
        auto checked = make_use(use._buffer, use._buffer->type, use._access);
        if (!checked) return std::unexpected(checked.error());
        auto found =
            std::find_if(result.begin(), result.end(), [&](const auto &old) { return old._buffer == use._buffer; });
        if (found == result.end())
            result.push_back(std::move(*checked));
        else if (found->_access != use._access)
            found->_access = runes::ResourceAccess::read_write;
    }
    return result;
}

std::vector<rhi::ResourceUsage> InteropAccess::resource_usages(std::span<const interop::BufferUse> uses, bool acquire) {
    std::vector<rhi::ResourceUsage> result;
    result.reserve(uses.size());
    for (const auto &use : uses)
        result.push_back(
            {use._buffer, acquire ? runes::ResourceAccess::read_write : use._access, rhi::PipelineStage::compute});
    return result;
}

std::shared_ptr<rhi::Completion> InteropAccess::completion(const interop::ProducerStatus &status) noexcept {
    return status._state ? status._state->completion : nullptr;
}

std::expected<void, Error> InteropAccess::validate_completion(const std::shared_ptr<rhi::Completion> &completion,
                                                              DeviceId device) {
    if (!completion || device == 0 || completion->device_id != device)
        return std::unexpected(invalid("native interop signal belongs to a different device"));
    if (completion->ready()) return completion->wait();
    return {};
}

bool InteropAccess::can_acquire(const CommandEncoder &encoder) noexcept {
    return !encoder._finished && encoder._list.commands.empty() && encoder._list.waits.empty() &&
           encoder._list.profile_ranges.empty();
}

std::expected<void, Error> InteropAccess::publish_acquire(CommandEncoder &encoder, DeviceId device,
                                                          std::shared_ptr<rhi::ExtensionCommand> command,
                                                          std::span<const std::shared_ptr<rhi::Completion>> waits) {
    if (!can_acquire(encoder)) return std::unexpected(invalid("native interop acquire requires an empty open encoder"));
    if (!command || waits.empty())
        return std::unexpected(invalid("native interop acquire requires a marker and at least one signal"));
    rhi::CommandList pending;
    pending.waits.reserve(waits.size());
    for (const auto &wait : waits) {
        if (auto valid = validate_completion(wait, device); !valid) return valid;
        if (std::find(pending.waits.begin(), pending.waits.end(), wait) == pending.waits.end())
            pending.waits.push_back(wait);
    }
    if (auto valid = command->validate(device); !valid) return valid;
    pending.commands.emplace_back(std::move(command));
    // No operations below this line can allocate. The ordinary submission path
    // rebuilds usages/dependencies and repeats ExtensionCommand::validate.
    static_assert(std::is_nothrow_move_assignable_v<rhi::CommandList>);
    encoder._list = std::move(pending);
    return {};
}
} // namespace runes::interop::detail

namespace runes::interop {
std::expected<ProducerStatus, Error> ProducerStatus::create() {
    return ProducerStatus{std::make_shared<runes::interop::detail::InteropProducerState>()};
}

std::expected<void, Error> ProducerStatus::complete(std::expected<void, Error> status) const {
    if (!_state)
        return std::unexpected(
            Error{.code = ErrorCode::invalid_binding, .message = "cannot complete an empty native producer status"});
    if (_state->claimed.exchange(true))
        return std::unexpected(
            Error{.code = ErrorCode::invalid_control_flow, .message = "native producer status was already completed"});
    // Match Runtime's allocation-failure boundary: do not catch bad_alloc and
    // pretend publication can be retried after Completion has claimed its state.
    _state->completion->finish(std::move(status));
    return {};
}

namespace detail {
std::expected<BufferUse, Error> make_buffer_use(std::shared_ptr<runes::rhi::BufferState> state, runes::Type type,
                                                runes::ResourceAccess access) {
    return runes::interop::detail::InteropAccess::make_use(std::move(state), type, access);
}
} // namespace detail
} // namespace runes::interop
