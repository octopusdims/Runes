#pragma once

#include "metal_resource.hpp"
#include <runes/runtime/rhi/command.hpp>

namespace runes::metal::detail {

class MetalCommandEncoder {
    __strong id<MTLDevice> _device;

  public:
    struct PendingReadback {
        std::shared_ptr<rhi::ReadbackState> result;
        __strong id<MTLBuffer> staging{nil};
        std::size_t row_bytes{0};
        std::size_t tight_row_bytes{0};
        std::uint32_t height{0};
    };
    explicit MetalCommandEncoder(id<MTLDevice> device) : _device{device} {}
    __strong id<MTLCounterSampleBuffer> samples{nil};
    const KernelProfile *profile{};
    std::size_t sample_index{};
    std::expected<void, Error> encode(const rhi::RecordedCommand &recorded, const rhi::NativeCommandContext &context,
                                      std::vector<PendingReadback> &readbacks);
};

} // namespace runes::metal::detail
