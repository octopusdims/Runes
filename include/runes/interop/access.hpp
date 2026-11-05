#pragma once

#include <runes/interop/common.hpp>
#include <runes/runtime/command_encoder.hpp>
#include <runes/runtime/submission.hpp>

namespace runes::interop::detail {
// Optional interop implementation seam. Typed wrapping still verifies the
// semantic descriptor and retained device; native validation precedes it.
struct InteropAccess {
    [[nodiscard]] static std::expected<interop::BufferUse, Error> make_use(std::shared_ptr<rhi::BufferState>,
                                                                           runes::Type, runes::ResourceAccess);
    [[nodiscard]] static const std::shared_ptr<rhi::BufferState> &buffer(const interop::BufferUse &use) noexcept {
        return use._buffer;
    }
    [[nodiscard]] static std::expected<std::vector<interop::BufferUse>, Error>
    normalize_uses(DeviceId device, std::span<const interop::BufferUse> uses);
    [[nodiscard]] static std::vector<rhi::ResourceUsage> resource_usages(std::span<const interop::BufferUse> uses,
                                                                         bool acquire = false);

    [[nodiscard]] static std::shared_ptr<rhi::Completion> completion(const interop::ProducerStatus &) noexcept;
    [[nodiscard]] static std::shared_ptr<rhi::Completion> completion(const Submission &submission) noexcept {
        return submission._state;
    }
    // Only polls a ready completion; never waits for pending work.
    [[nodiscard]] static std::expected<void, Error> validate_completion(const std::shared_ptr<rhi::Completion> &,
                                                                        DeviceId);
    [[nodiscard]] static bool can_acquire(const CommandEncoder &) noexcept;
    // Prepare the complete initial marker+wait list before replacing an empty
    // encoder. Allocation/validation failure leaves the original encoder intact.
    [[nodiscard]] static std::expected<void, Error>
    publish_acquire(CommandEncoder &, DeviceId, std::shared_ptr<rhi::ExtensionCommand>,
                    std::span<const std::shared_ptr<rhi::Completion>> waits);

    template <interop::BufferElement T>
    [[nodiscard]] static std::expected<Buffer<T>, Error> wrap_buffer(std::shared_ptr<rhi::BufferState> state) {
        auto checked = make_use(state, runes::type_of<T>(), runes::ResourceAccess::read);
        if (!checked) return std::unexpected(checked.error());
        return Buffer<T>{std::move(state)};
    }
};
} // namespace runes::interop::detail
