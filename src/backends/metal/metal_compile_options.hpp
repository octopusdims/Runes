#pragma once

#import <Metal/Metal.h>

namespace runes::metal::detail {

inline void configure_math_options(MTLCompileOptions *options, bool fast_math = false) {
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
    if (@available(macOS 15.0, *)) {
        options.mathMode = fast_math ? MTLMathModeFast : MTLMathModeSafe;
        // Retain the SDK's default finite-function accuracy. Strict exceptional
        // values are handled locally in MSL; Precise changes ordinary results.
        options.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsFast;
    } else
#endif
    {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        options.fastMathEnabled = fast_math;
#pragma clang diagnostic pop
    }
}

} // namespace runes::metal::detail
