#pragma once

#include <cstdint>

namespace runes::graphics {

struct Viewport {
    double x{0.0};
    double y{0.0};
    double width{0.0};
    double height{0.0};
    double near_depth{0.0};
    double far_depth{1.0};
};

struct ScissorRect {
    std::uint32_t x{0};
    std::uint32_t y{0};
    std::uint32_t width{0};
    std::uint32_t height{0};
};

} // namespace runes::graphics
