#pragma once

#include <memory>
#include <utility>
#include <runes/runtime/rhi/resource.hpp>

namespace runes::raytracing {

class TriangleMesh {
    std::shared_ptr<runes::detail::AccelerationStructureState> _state;
public:
    TriangleMesh() = default;
    explicit TriangleMesh(std::shared_ptr<runes::detail::AccelerationStructureState> state)
        : _state{std::move(state)} {}
    [[nodiscard]] bool valid() const noexcept { return static_cast<bool>(_state); }
    [[nodiscard]] const auto &state() const noexcept { return _state; }
};

} // namespace runes::raytracing
