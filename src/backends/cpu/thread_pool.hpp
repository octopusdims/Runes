#pragma once

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace runes::cpu::internal {

// A device owns one pool. Concurrent streams serialize dispatch scheduling,
// while groups within each dispatch execute concurrently. No per-lane tasks.
class ThreadPool {
    std::mutex _submit, _mutex;
    std::condition_variable _ready, _done;
    std::vector<std::thread> _workers;
    std::function<void(std::size_t)> _task;
    std::atomic_size_t _next{0};
    std::size_t _count{}, _generation{}, _remaining{};
    std::exception_ptr _error;
    bool _stop{};

  public:
    explicit ThreadPool(unsigned count) {
        count = std::max(1u, count ? count : std::thread::hardware_concurrency());
        try {
            for (unsigned i = 0; i < count; ++i) {
                _workers.emplace_back([this] {
                    std::size_t generation = 0;
                    std::unique_lock lock{_mutex};
                    for (;;) {
                        _ready.wait(lock, [&] { return _stop || generation != _generation; });
                        if (_stop)
                            return;
                        generation = _generation;
                        lock.unlock();
                        try {
                            for (;;) {
                                const auto index = _next.fetch_add(1, std::memory_order_relaxed);
                                if (index >= _count)
                                    break;
                                _task(index);
                            }
                        } catch (...) {
                            std::scoped_lock error_lock{_mutex};
                            if (!_error)
                                _error = std::current_exception();
                        }
                        lock.lock();
                        if (--_remaining == 0)
                            _done.notify_one();
                    }
                });
            }
        } catch (...) {
            stop();
            throw;
        }
    }
    ~ThreadPool() { stop(); }
    ThreadPool(const ThreadPool &) = delete;
    ThreadPool &operator=(const ThreadPool &) = delete;
    void run(std::size_t count, std::function<void(std::size_t)> task) {
        if (!count)
            return;
        std::scoped_lock submission{_submit};
        std::unique_lock lock{_mutex};
        _task = std::move(task);
        _count = count;
        _next.store(0, std::memory_order_relaxed);
        _error = {};
        _remaining = _workers.size();
        ++_generation;
        _ready.notify_all();
        _done.wait(lock, [&] { return _remaining == 0; });
        _task = {};
        if (_error)
            std::rethrow_exception(_error);
    }

  private:
    void stop() noexcept {
        {
            std::scoped_lock lock{_mutex};
            _stop = true;
        }
        _ready.notify_all();
        for (auto &worker : _workers)
            if (worker.joinable())
                worker.join();
    }
};

} // namespace runes::cpu::internal
