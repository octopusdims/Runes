#pragma once

#include "metal_resource.hpp"

namespace runes::metal::detail {

class MetalAccelerationStructure final : public rhi::AccelerationStructureState {
  public:
    __strong id<MTLAccelerationStructure> handle{nil};
    void *native_handle() const noexcept override { return (__bridge void *)handle; }
};

} // namespace runes::metal::detail
