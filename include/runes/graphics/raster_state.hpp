#pragma once

#include <cstdint>

namespace runes::graphics {

enum class CullMode : std::uint8_t { none, front, back };
enum class FrontFace : std::uint8_t { counter_clockwise, clockwise };
enum class CompareFunction : std::uint8_t { always, less, less_equal };

struct BlendState {
    bool enabled{false};
};

struct DepthState {
    bool enabled{false};
    bool write_enabled{true};
    CompareFunction compare{CompareFunction::less};
};

struct PipelineDesc {
    CullMode cull{CullMode::none};
    FrontFace front_face{FrontFace::counter_clockwise};
    BlendState blend{};
    DepthState depth{};
    bool optimize_ir{true};
    bool spirv_immutable_locals{true};
};

} // namespace runes::graphics
