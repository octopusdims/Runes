#pragma once

#include <runes/runtime/compute_features.hpp>
#include <runes/runtime/rhi/device_extension.hpp>

namespace runes::rhi {

// Existing custom DeviceImpl classes need no new virtual member or override.
class ComputeFeaturesExtension final : public DeviceExtension {
  public:
    static constexpr std::string_view extension_name = "runes.compute_features";
    ComputeFeatures features;
    explicit ComputeFeaturesExtension(ComputeFeatures value) : features{std::move(value)} {}
};

} // namespace runes::rhi
