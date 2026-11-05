#pragma once

#include <runes/runtime/rhi/device_interface.hpp>
#include <runes/runtime/rhi/presentation_interface.hpp>

namespace runes::cpu::internal {

std::expected<std::shared_ptr<rhi::SwapchainImpl>, Error> make_swapchain(const std::shared_ptr<rhi::DeviceImpl> &,
                                                                         NativeSurface, SwapchainOptions);

} // namespace runes::cpu::internal
