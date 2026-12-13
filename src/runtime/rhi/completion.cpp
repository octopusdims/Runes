#include <runes/runtime/rhi/completion.hpp>

namespace runes::rhi {
namespace {
// User exceptions must never unwind through a GPU completion handler or CPU worker.
void invoke_callback_safely(const CompletionCallback &callback,
                            const std::expected<SubmissionProfile, Error> &result) noexcept {
    try {
        callback(result);
    } catch (...) {
    }
}
} // namespace

void Completion::publish(std::expected<void, Error> result, std::optional<double> gpu_ms) {
    // A callback may release the caller's last handle while more callbacks remain.
    [[maybe_unused]] const auto keep_alive = weak_from_this().lock();
    std::vector<CompletionCallback> callbacks;
    {
        std::scoped_lock lock{_callback_mutex};
        if (result) {
            profile_data.elapsed_ms =
                std::chrono::duration<double, std::milli>{std::chrono::steady_clock::now() - _start}.count();
            profile_data.gpu_ms = gpu_ms;
            _result = std::move(profile_data);
        } else {
            _result = std::unexpected(result.error());
        }
        callbacks.swap(_callbacks);
        promise.set_value(std::move(result));
    }
    for (const auto &callback : callbacks) {
        invoke_callback_safely(callback, *_result);
    }
}

void Completion::finish(std::expected<void, Error> result, std::optional<double> gpu_ms) {
    if (completed.exchange(true)) {
        return;
    }
    if (dependencies.empty()) {
        publish(std::move(result), gpu_ms);
        return;
    }
    // A GPU event can signal before its host completion handler runs. Never block a
    // backend callback thread waiting for another callback on that same thread.
    struct Join {
        std::mutex mutex;
        std::size_t remaining;
        std::expected<void, Error> result;
    };
    // Finished events must not retain the entire history of a queued loop.
    // Pending upstream callbacks retain this completion until the join publishes.
    auto upstream = std::move(dependencies);
    auto join = std::make_shared<Join>();
    join->remaining = upstream.size();
    join->result = std::move(result);
    for (const auto &dependency : upstream) {
        dependency->on_complete([self = shared_from_this(), join, gpu_ms](auto status) {
            std::unique_lock lock{join->mutex};
            if (!status && join->result) {
                join->result = std::unexpected(status.error());
            }
            if (--join->remaining == 0) {
                auto combined = std::move(join->result);
                lock.unlock();
                self->publish(std::move(combined), gpu_ms);
            }
        });
    }
}

void Completion::on_complete(CompletionCallback callback) const {
    std::unique_lock lock{_callback_mutex};
    if (!_result) {
        _callbacks.push_back(std::move(callback));
        return;
    }
    auto result = *_result;
    lock.unlock();
    invoke_callback_safely(callback, result);
}

std::expected<SubmissionProfile, Error> Completion::profile() const {
    if (auto status = wait(); !status) {
        return std::unexpected(status.error());
    }
    std::scoped_lock lock{_callback_mutex};
    return **_result;
}

} // namespace runes::rhi
