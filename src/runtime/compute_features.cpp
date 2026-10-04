#include <runes/compute/features.hpp>
#include <runes/runtime/device.hpp>

namespace runes {
std::expected<ComputeFeatures, Error> query_compute_features(const Device &device) {
    if (!device.valid()) {
        return std::unexpected(Error{.code = ErrorCode::invalid_binding,
                                     .message = "compute feature query requires a valid device"});
    }
    auto extension = device.implementation()->extension(detail::ComputeFeaturesExtension::extension_name);
    if (!extension) return std::unexpected(extension.error());
    const auto typed = std::dynamic_pointer_cast<detail::ComputeFeaturesExtension>(*extension);
    if (!typed) {
        return std::unexpected(Error{.code = ErrorCode::invalid_program,
                                     .message = "compute feature extension has an incompatible type"});
    }
    auto result = typed->features;
    result.device_id = device.id();
    return result;
}
} // namespace runes
