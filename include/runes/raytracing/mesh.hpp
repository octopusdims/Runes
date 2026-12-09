#pragma once

#include <memory>
#include <utility>
#include <runes/runtime/rhi/resource.hpp>

namespace runes::raytracing {

class Geometry {
    std::shared_ptr<runes::rhi::AccelerationStructureState> _state;

  public:
    Geometry() = default;
    explicit Geometry(std::shared_ptr<runes::rhi::AccelerationStructureState> state) : _state{std::move(state)} {}
    [[nodiscard]] bool valid() const noexcept { return static_cast<bool>(_state); }
    [[nodiscard]] const auto &state() const noexcept { return _state; }
};

using TriangleMesh = Geometry;

} // namespace runes::raytracing
