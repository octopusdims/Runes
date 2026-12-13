#include "metal_stream.hpp"
#include "metal_device.hpp"
#include "metal_command_encoder.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

namespace runes::metal::detail {
namespace {
class HostCompletion final : public MetalCompletion {
    std::atomic_bool _signaled{false};

  public:
    void finish_from_host(std::expected<void, Error> result) override {
        if (_signaled.exchange(true)) return;
        event.signaledValue = value;
        finish(std::move(result));
    }
};
} // namespace

std::expected<std::shared_ptr<rhi::Completion>, Error> MetalDevice::create_completion_source() {
    @autoreleasepool {
        auto completion = std::make_shared<HostCompletion>();
        completion->device_id = device_id();
        completion->event = [(__bridge id<MTLDevice>)native_handle() newSharedEvent];
        completion->value = 1;
        if (!completion->event)
            return std::unexpected(Error{.code = ErrorCode::execution_failed,
                                         .message = "Metal could not allocate a host completion event"});
        return completion;
    }
}

std::expected<void, Error> MetalStream::validate_submission() const {
#ifdef RUNES_ENABLE_NATIVE_INTEROP
    if (native_interop_callback_running()) {
        return std::unexpected(Error{.code = ErrorCode::invalid_control_flow,
                                     .message = "native interop callbacks cannot submit Runes work recursively"});
    }
#endif
    return {};
}

std::expected<std::shared_ptr<rhi::Completion>, Error> MetalStream::enqueue_prepared(rhi::CommandList list) {
    @autoreleasepool {
        auto completion = std::make_shared<MetalCompletion>();
        completion->device_id = device_id();
        completion->dependencies = list.waits;
        list.initialize_profile(*completion);
        std::scoped_lock lock{_mutex};
        if (_value == std::numeric_limits<std::uint64_t>::max()) {
            return std::unexpected(
                Error{.code = ErrorCode::execution_failed, .message = "Metal stream timeline is exhausted"});
        }
        auto cb = [_queue commandBuffer];
        if (cb == nil) {
            return std::unexpected(
                Error{.code = ErrorCode::execution_failed, .message = "Metal could not allocate a command buffer"});
        }
        for (const auto &wait : list.waits) {
            auto point = std::dynamic_pointer_cast<MetalCompletion>(wait);
            if (!point) {
                return std::unexpected(
                    Error{.code = ErrorCode::invalid_binding, .message = "event is not a Metal completion point"});
            }
            [cb encodeWaitForEvent:point->event value:point->value];
        }

        std::vector<id<MTLFence>> fences(list.commands.size(), nil);
        for (const auto &dependency : list.dependencies) {
            if (fences[dependency.before] == nil) {
                fences[dependency.before] = [_device newFence];
                if (fences[dependency.before] == nil) {
                    return std::unexpected(Error{.code = ErrorCode::execution_failed,
                                                 .message = "Metal could not allocate a dependency fence"});
                }
            }
        }
        MetalCommandEncoder encoder{_device};
        std::vector<MetalCommandEncoder::PendingReadback> readbacks;
        // build_dependencies emits edges sorted by destination command.
        auto edge = list.dependencies.begin();
        std::vector<std::size_t> waited(list.commands.size(), list.commands.size());
        std::vector<void *> waits;
        for (std::size_t i = 0; i < list.commands.size(); ++i) {
            waits.clear();
            for (; edge != list.dependencies.end() && edge->after == i; ++edge) {
                if (waited[edge->before] == i) continue;
                waited[edge->before] = i;
                waits.push_back((__bridge void *)fences[edge->before]);
            }
            rhi::NativeCommandContext context{rhi::BackendKind::metal, device_id(), (__bridge void *)cb, waits,
                                              (__bridge void *)fences[i]};
            auto result = encoder.encode(list.commands[i], context, readbacks);
            if (!result) {
                return std::unexpected(result.error());
            }
        }

        completion->event = _timeline;
        completion->value = ++_value;
        [cb encodeSignalEvent:_timeline value:completion->value];
        auto retained = std::make_shared<rhi::CommandList>(std::move(list));
        [cb addCompletedHandler:^(id<MTLCommandBuffer> finished) {
          @autoreleasepool {
              (void)retained; // Commands retain resources, pipelines, and upload staging through
                              // completion.
              if (finished.status == MTLCommandBufferStatusError) {
                  completion->finish(std::unexpected(Error{.code = ErrorCode::execution_failed,
                                                           .message = "Metal command buffer failed: " +
                                                                      from_ns(finished.error.localizedDescription)}));
                  // Failed GPU work must not strand streams waiting for its event.
                  if (completion->event.signaledValue < completion->value) {
                      completion->event.signaledValue = completion->value;
                  }
                  return;
              }
              for (const auto &readback : readbacks) {
                  if (readback.row_bytes == 0) {
                      std::memcpy(readback.result->bytes.data(), readback.staging.contents,
                                  readback.result->bytes.size());
                  } else {
                      for (std::size_t y = 0; y < readback.height; ++y) {
                          std::memcpy(readback.result->bytes.data() + y * readback.tight_row_bytes,
                                      static_cast<const std::byte *>(readback.staging.contents) +
                                          y * readback.row_bytes,
                                      readback.tight_row_bytes);
                      }
                  }
              }
              const auto gpu_ms = (finished.GPUEndTime - finished.GPUStartTime) * 1000.0;
              completion->finish({},
                                 std::isfinite(gpu_ms) && gpu_ms > 0 ? std::optional<double>{gpu_ms} : std::nullopt);
          }
        }];
        [cb commit]; // Commit while holding the stream lock: order is defined before returning.
        return completion;
    }
}

} // namespace runes::metal::detail
