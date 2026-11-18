#pragma once

#include <runes/runtime/rhi/command.hpp>
#include <mutex>

namespace runes::rhi {
class DeviceImpl;
class StreamImpl;

[[nodiscard]] std::expected<std::shared_ptr<Completion>, Error>
submit_commands(const std::shared_ptr<DeviceImpl> &device, const std::shared_ptr<StreamImpl> &stream,
                CommandList commands);

class StreamImpl {
    friend std::expected<std::shared_ptr<Completion>, Error>
    submit_commands(const std::shared_ptr<DeviceImpl> &, const std::shared_ptr<StreamImpl> &, CommandList);

    const DeviceId _device_id;
    std::mutex _ordering_mutex;
    // Explicit waits also belong to the next command batch's error dependency
    // list. Queue order alone cannot propagate a failed wait to that batch.
    std::vector<std::shared_ptr<Completion>> _pending_waits;

  protected:
    explicit StreamImpl(DeviceId device_id) noexcept : _device_id{device_id} {}

    // Called before taking the submission lock so native encoding callbacks
    // can reject recursive submission.
    [[nodiscard]] virtual std::expected<void, Error> validate_submission() const { return {}; }
    // Commit in submission order without a host wait. Initialize completion
    // dependencies from the validated list before starting execution.
    [[nodiscard]] virtual std::expected<std::shared_ptr<Completion>, Error> enqueue_prepared(CommandList commands) = 0;

  public:
    virtual ~StreamImpl() = default;
    [[nodiscard]] DeviceId device_id() const noexcept { return _device_id; }
};

} // namespace runes::rhi
