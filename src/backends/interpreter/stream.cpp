#include "stream.hpp"
#include "command.hpp"
#include <condition_variable>
#include <deque>
#include <thread>

namespace runes::interpreter::detail {

namespace {
class InterpreterStream final : public rhi::StreamImpl {
    struct Work {
        rhi::CommandList list;
        std::shared_ptr<rhi::Completion> completion;
    };
    struct Queue {
        std::mutex mutex;
        std::condition_variable changed;
        std::deque<Work> work;
        bool stopping{false};
    };
    std::shared_ptr<Queue> _queue{std::make_shared<Queue>()};
    std::thread _worker;

  public:
    explicit InterpreterStream(DeviceId device)
        : rhi::StreamImpl{device}, _worker{[queue = _queue] {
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

  private:
    std::expected<std::shared_ptr<rhi::Completion>, Error> enqueue_prepared(rhi::CommandList list) override {
        auto completion = std::make_shared<rhi::Completion>();
        completion->device_id = device_id();
        completion->dependencies = list.waits;
        list.initialize_profile(*completion);
        {
            std::scoped_lock lock{_queue->mutex};
            _queue->work.push_back({std::move(list), completion});
        }
        _queue->changed.notify_one();
        return completion;
    }
};
} // namespace

std::shared_ptr<rhi::StreamImpl> create_stream(DeviceId device) { return std::make_shared<InterpreterStream>(device); }

} // namespace runes::interpreter::detail
