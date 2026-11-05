#pragma once

#include "metal_ray_resource.hpp"
#include <runes/runtime/rhi/command.hpp>

namespace runes::metal::detail {

class BuildCommand final : public rhi::ExtensionCommand {
  public:
    std::shared_ptr<MetalAccelerationStructure> target;
    std::shared_ptr<MetalBuffer> scratch;
    std::vector<std::shared_ptr<MetalBuffer>> inputs;
    __strong MTLAccelerationStructureDescriptor *descriptor{nil};

    std::vector<rhi::ResourceUsage> resource_usages() const override;
    std::expected<void, Error> validate(DeviceId device) const override;
    std::expected<void, Error> encode(const rhi::NativeCommandContext &context) const override;
};

} // namespace runes::metal::detail
