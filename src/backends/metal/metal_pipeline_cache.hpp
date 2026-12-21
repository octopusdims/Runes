#pragma once

#import <Metal/Metal.h>
#include "core/shader_disk_cache.hpp"
#include <runes/runtime/diagnostics.hpp>

namespace runes::metal::detail {

id<MTLComputePipelineState> compute_pipeline(id<MTLDevice> device, id<MTLFunction> function,
                                             MTLCompileOptions *options, std::string_view source, bool fast_math,
                                             runes::detail::ShaderDiskCache &cache,
                                             CompilationDiagnostics *diagnostics, NSError **error);

} // namespace runes::metal::detail
