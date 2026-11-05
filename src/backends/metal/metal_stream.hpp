#pragma once

#include "metal_resource.hpp"
#include <runes/runtime/rhi/stream_interface.hpp>

namespace runes::metal::detail {

class MetalStream final : public rhi::StreamImpl {
    DeviceId _device_id;
    __strong id<MTLDevice> _device;
    __strong id<MTLCommandQueue> _queue;
    __strong id<MTLSharedEvent> _timeline;
    std::mutex _mutex;
    std::uint64_t _value{0};

  public:
    MetalStream(DeviceId device_id, id<MTLDevice> device, id<MTLCommandQueue> queue,
                id<MTLSharedEvent> timeline)
        : _device_id{device_id}, _device{device}, _queue{queue}, _timeline{timeline} {}
    std::expected<std::shared_ptr<rhi::Completion>, Error> enqueue_prepared(rhi::CommandList list) override;
    std::expected<void, Error> validate_submission() const override;
};

} // namespace runes::metal::detail
