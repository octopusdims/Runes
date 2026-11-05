#pragma once

#include <runes/raytracing/mesh.hpp>
#include <runes/raytracing/detail/capture.hpp>

namespace runes::raytracing {

class Accel {
    std::shared_ptr<runes::detail::AccelerationStructureState> _state;
public:
    Accel() = default;
    explicit Accel(std::shared_ptr<runes::detail::AccelerationStructureState> state)
        : _state{std::move(state)} {}
    [[nodiscard]] bool valid() const noexcept { return static_cast<bool>(_state); }
    [[nodiscard]] const auto &state() const noexcept { return _state; }
    [[nodiscard]] runes::detail::ResourceBinding binding() const noexcept {
        return {.kind = runes::ParameterKind::acceleration_structure, .acceleration_structure = _state};
    }
    [[nodiscard]] runes::detail::CapturedAccel operator->() const {
        return runes::detail::CapturedAccel{binding()};
    }
    [[nodiscard]] operator dsl::AccelRef() const {
        return runes::detail::capture_accel(binding(), SourceLocation::current());
    }
};

struct Instance {
    TriangleMesh mesh;
    // Column-major, matching runes::float4x4; affine and invertible.
    float4x4 object_to_world{{float4{1, 0, 0, 0}, float4{0, 1, 0, 0},
                              float4{0, 0, 1, 0}, float4{0, 0, 0, 1}}};
    std::uint32_t mask{0xff};
};

} // namespace runes::raytracing
