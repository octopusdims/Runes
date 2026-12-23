#include "command_queue.hpp"
#include "pipeline.hpp"
#include "resource.hpp"
#include <cstring>
namespace runes::cpu::detail {
namespace {
std::expected<void, Error> execute(const rhi::RecordedCommand &recorded, ThreadPool &pool, DeviceId device) {
    return std::visit(
        [&](const auto &command) -> std::expected<void, Error> {
            using T = std::decay_t<decltype(command)>;
            if constexpr (std::same_as<T, rhi::DispatchCommand>) {
                return dispatch(command, pool);
            } else if constexpr (std::same_as<T, rhi::BufferCopyCommand>) {
                auto target = storage(*command.target), source = storage(*command.source);
                auto copy = [&] {
                    if (command.count)
                        std::memmove(target.data() + command.target_offset * command.target->element_size,
                                     source.data() + command.source_offset * command.source->element_size,
                                     command.count * command.source->element_size);
                };
                if (command.source == command.target) {
                    std::scoped_lock lock{command.source->mutex};
                    copy();
                } else {
                    std::scoped_lock lock{command.source->mutex, command.target->mutex};
                    copy();
                }
            } else if constexpr (std::same_as<T, rhi::BufferUploadCommand> ||
                                 std::same_as<T, rhi::TextureUploadCommand>) {
                auto target = storage(*command.target);
                std::size_t offset = 0;
                if constexpr (std::same_as<T, rhi::BufferUploadCommand>) offset = command.offset;
                else offset = command.target->level_offset(command.level);
                std::scoped_lock lock{command.target->mutex};
                if (!command.data.empty())
                    std::memcpy(target.data() + offset, command.data.data(), command.data.size());
            } else if constexpr (std::same_as<T, rhi::BufferDownloadCommand> ||
                                 std::same_as<T, rhi::TextureDownloadCommand>) {
                auto source = storage(*command.source);
                std::size_t offset = 0;
                if constexpr (std::same_as<T, rhi::BufferDownloadCommand>) offset = command.offset;
                else offset = command.source->level_offset(command.level);
                std::scoped_lock lock{command.source->mutex};
                if (!command.result->bytes.empty())
                    std::memcpy(command.result->bytes.data(), source.data() + offset, command.result->bytes.size());
            } else if constexpr (std::same_as<T, std::shared_ptr<rhi::ExtensionCommand>>)
                return command->encode({.backend = rhi::BackendKind::cpu, .device_id = device});
            else
                return std::unexpected(Error{.code = ErrorCode::unsupported,
                                             .message = "CPU backend does not support native extension commands"});
            return {};
        },
        recorded);
}
} // namespace

CommandQueue::CommandQueue(DeviceId device, std::shared_ptr<ThreadPool> pool)
    : _device(device), _worker([queue = _queue, pool = std::move(pool), device] {
          for (;;) {
              Work work;
              {
                  std::unique_lock lock{queue->mutex};
                  queue->ready.wait(lock, [&] { return queue->stopped || !queue->work.empty(); });
                  if (queue->work.empty()) return;
                  work = std::move(queue->work.front());
                  queue->work.pop_front();
              }
              std::expected<void, Error> result;
              try {
                  auto &profile = work.completion->profile_data;
                  using Clock = std::chrono::steady_clock;
                  const auto ms = [](auto start) {
                      return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
                  };
                  const bool detailed = !profile.kernels.empty();
                  if (detailed) profile.queue_ms = ms(work.queued);
                  const auto waiting = detailed ? Clock::now() : Clock::time_point{};
                  for (const auto &dependency : work.commands.waits) {
                      result = dependency->wait();
                      if (!result) break;
                  }
                  if (detailed) profile.dependency_wait_ms = ms(waiting);
                  std::size_t dispatch{};
                  if (result)
                      for (const auto &command : work.commands.commands) {
                          const bool measure = detailed && std::holds_alternative<rhi::DispatchCommand>(command);
                          const auto start = measure ? Clock::now() : Clock::time_point{};
                          result = execute(command, *pool, device);
                          if (measure) {
                              auto &k = profile.kernels[dispatch++];
                              k.cpu_ms = ms(start);
                              k.timing_source = "cpu_steady_clock";
                          }
                          if (!result) break;
                      }
              } catch (const std::exception &error) {
                  result = std::unexpected(Error{.code = ErrorCode::execution_failed, .message = error.what()});
              }
              // Release reservations even when a dependency or command failed,
              // before publishing completion to callers that may reserve again.
              work.commands = {};
              work.completion->finish(std::move(result));
          }
      }) {}
CommandQueue::~CommandQueue() {
    {
        std::scoped_lock lock{_queue->mutex};
        _queue->stopped = true;
    }
    _queue->ready.notify_all();
    if (_worker.get_id() == std::this_thread::get_id())
        _worker.detach();
    else
        _worker.join();
}
std::expected<std::shared_ptr<rhi::Completion>, Error> CommandQueue::enqueue(rhi::CommandList commands) {
    auto completion = std::make_shared<rhi::Completion>();
    completion->device_id = _device;
    completion->dependencies = commands.waits;
    commands.initialize_profile(*completion);
    {
        std::scoped_lock lock{_queue->mutex};
        const auto queued = completion->profile_data.kernels.empty() ? std::chrono::steady_clock::time_point{}
                                                                     : std::chrono::steady_clock::now();
        _queue->work.push_back({std::move(commands), completion, queued});
    }
    _queue->ready.notify_one();
    return completion;
}

} // namespace runes::cpu::detail
