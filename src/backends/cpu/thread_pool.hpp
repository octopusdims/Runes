#pragma once

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace runes::cpu::detail {

// A device owns one pool. Concurrent streams serialize dispatch scheduling,
// while groups within each dispatch execute concurrently. No per-lane tasks.
class ThreadPool {
    std::mutex _submit, _mutex;
    std::condition_variable _ready, _done;
    std::vector<std::thread> _workers;
    std::function<void(std::size_t)> _task;
    std::atomic_size_t _next{0};
    std::size_t _count{}, _chunk{}, _generation{}, _remaining{};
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
                                const auto first = _next.fetch_add(_chunk, std::memory_order_relaxed);
                                if (first >= _count) break;
                                const auto end = first + std::min(_chunk, _count - first);
                                for (auto i = first; i < end; ++i) _task(i);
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
        if (count == 1) {
            task(0);
            return;
        }
        std::unique_lock lock{_mutex};
        _task = std::move(task);
        _count = count;
        // Amortize the shared counter on large grids. Keep enough chunks
        // per worker for kernels with uneven control flow.
        _chunk = std::clamp<std::size_t>(count / _workers.size() / 32, 1, 8);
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

} // namespace runes::cpu::detail
