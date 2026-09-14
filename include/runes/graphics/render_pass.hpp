#pragma once

#include <runes/math/types.hpp>

namespace runes::graphics {

struct RenderPassDesc {
    float4 clear_color{0.0f, 0.0f, 0.0f, 1.0f};
    float clear_depth{1.0f};
    bool clear{true};
};

} // namespace runes::graphics
