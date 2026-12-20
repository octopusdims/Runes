#pragma once
#include "vulkan_device.hpp"

namespace runes::vulkan::detail {
// The caller owns the resulting pipeline. A missing/unusable cache is optional.
VkResult create_compute_pipeline(NativeDevice &, VkComputePipelineCreateInfo, VkPipeline &,
                                 CompilationDiagnostics *);
} // namespace runes::vulkan::detail
