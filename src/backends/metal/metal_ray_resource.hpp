#pragma once

#include "metal_resource.hpp"

namespace runes::metal::detail {

class MetalAccelerationStructure final : public rhi::AccelerationStructureState {
  public:
    __strong id<MTLAccelerationStructure> handle{nil};
    std::uint32_t primitive_base{};
    std::shared_ptr<MetalBuffer> primitive_bases;
    std::shared_ptr<MetalBuffer> scene_arguments;
    std::vector<std::shared_ptr<MetalAccelerationStructure>> groups;
    void *native_handle() const noexcept override { return (__bridge void *)handle; }
};

} // namespace runes::metal::detail
