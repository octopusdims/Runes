#pragma once

#include <atomic>
#include <chrono>
#include <expected>
#include <future>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <vector>

#include <runes/error.hpp>
#include <runes/runtime/rhi/device_info.hpp>
#include <runes/runtime/profiling.hpp>

namespace runes::rhi {

struct Completion : std::enable_shared_from_this<Completion> {
    DeviceId device_id{0};
    std::promise<std::expected<void, Error>> promise;
    std::shared_future<std::expected<void, Error>> future{promise.get_future().share()};
    std::atomic_bool completed{false};
    // Backends must set dependencies BEFORE making the submission executable.
    std::vector<std::shared_ptr<Completion>> dependencies;
    // Filled by the backend before finish(), then published atomically with completion.
    SubmissionProfile profile_data;
    virtual ~Completion() = default;

    void finish(std::expected<void, Error> result = {}, std::optional<double> gpu_ms = {});
    // Host producers release the native wait point as well as host consumers.
    virtual void finish_from_host(std::expected<void, Error> result = {}) {
        finish(std::move(result));
    }
    void on_complete(CompletionCallback callback) const;
    [[nodiscard]] std::expected<SubmissionProfile, Error> profile() const;
    [[nodiscard]] bool ready() const {
        return wait_for(std::chrono::nanoseconds{0});
    }
    [[nodiscard]] bool wait_for(std::chrono::nanoseconds timeout) const {
        return future.wait_for(timeout) == std::future_status::ready;
    }
    [[nodiscard]] std::expected<void, Error> wait() const {
        return future.get();
    }

private:
    const std::chrono::steady_clock::time_point _start{std::chrono::steady_clock::now()};
    mutable std::mutex _callback_mutex;
    mutable std::vector<CompletionCallback> _callbacks;
    std::optional<std::expected<SubmissionProfile, Error>> _result;
    void publish(std::expected<void, Error> result, std::optional<double> gpu_ms);
};

struct ReadbackState {
    mutable std::mutex mutex;
    std::shared_ptr<Completion> completion;
    std::vector<std::byte> bytes;
};

// Waits for successful completion. The bytes are then immutable; callers must
// retain state for the lifetime of the returned view.
[[nodiscard]] std::expected<std::span<const std::byte>, Error>
readback_result(const std::shared_ptr<ReadbackState> &state);

} // namespace runes::rhi
