#include "stream.hpp"
#include "command.hpp"
#include <condition_variable>
#include <deque>
#include <thread>

namespace runes::interpreter::internal {

class InterpreterStream final : public detail::StreamImpl {
    struct Work {
        detail::CommandList list;
        std::shared_ptr<detail::Completion> completion;
    };
    struct Queue {
        std::mutex mutex;
        std::condition_variable changed;
        std::deque<Work> work;
        bool stopping{false};
    };
    DeviceId _device;
    std::shared_ptr<Queue> _queue{std::make_shared<Queue>()};
    std::thread _worker;

  public:
    explicit InterpreterStream(DeviceId device)
        : _device{device}, _worker{[queue = _queue] {
              for (;;) {
                  Work work;
                  {
                      std::unique_lock lock{queue->mutex};
                      queue->changed.wait(lock, [&] { return queue->stopping || !queue->work.empty(); });
                      if (queue->work.empty()) {
                          return;
                      }
                      work = std::move(queue->work.front());
                      queue->work.pop_front();
                  }
                  std::expected<void, Error> result;
                  try {
                      for (const auto &wait : work.list.waits) {
                          result = wait->wait();
                          if (!result) {
                              break;
                          }
                      }
                      if (result) {
                          // A serial stream implements every resource dependency by command order.
                          for (const auto &command : work.list.commands) {
                              result = execute_command(command);
                              if (!result) {
                                  break;
                              }
                          }
                      }
                  } catch (const std::exception &error) {
                      result = std::unexpected(Error{.code = ErrorCode::execution_failed, .message = error.what()});
                  }
                  work.completion->finish(std::move(result));
              }
          }} {}

    ~InterpreterStream() override {
        {
            std::scoped_lock lock{_queue->mutex};
            _queue->stopping = true;
        }
        _queue->changed.notify_all();
        // The final resource reference may be released by this stream's own worker.
        if (_worker.get_id() == std::this_thread::get_id()) {
            _worker.detach();
        } else {
            _worker.join();
        }
    }

    std::expected<std::shared_ptr<detail::Completion>, Error> enqueue(detail::CommandList list) override {
        if (auto valid = detail::validate_immutable_writes(list); !valid) return std::unexpected(valid.error());
        auto completion = std::make_shared<detail::Completion>();
        completion->device_id = _device;
        completion->dependencies = list.waits;
        {
            std::scoped_lock lock{_queue->mutex};
            _queue->work.push_back({std::move(list), completion});
        }
        _queue->changed.notify_one();
        return completion;
    }
};

std::shared_ptr<detail::StreamImpl> create_stream(DeviceId device) {
    return std::make_shared<InterpreterStream>(device);
}

} // namespace runes::interpreter::internal
