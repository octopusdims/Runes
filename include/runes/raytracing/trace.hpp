#pragma once

#include <runes/raytracing/ray.hpp>
#include <runes/raytracing/hit.hpp>
#include <runes/dsl/operators.hpp>
#include <runes/dsl/resource_argument.hpp>

namespace runes::dsl::detail {

template <ResourceIndexArgument M>
[[nodiscard]] ast::ExprId record_trace(Recorder &owner, std::uint32_t parameter, const Ray &ray, M &&mask, bool closest,
                                       SourceLocation location) {
    const auto origin = detail::as_value<float3>(ray.origin);
    const auto direction = detail::as_value<float3>(ray.direction);
    const auto origin_tmin = make_float4(extract<0>(origin), extract<1>(origin), extract<2>(origin), ray.t_min);
    const auto direction_tmax =
        make_float4(extract<0>(direction), extract<1>(direction), extract<2>(direction), ray.t_max);
    const auto cull_mask = detail::resource_index(std::forward<M>(mask), location);
    return owner.trace(parameter, origin_tmin.node(), direction_tmax.node(), cull_mask.node(), closest,
                       std::move(location));
}

} // namespace runes::dsl::detail

namespace runes::dsl {

class AccelRef {
    detail::Recorder *_builder;
    std::uint32_t _parameter;
    std::weak_ptr<const ast::Function> _context;

  public:
    AccelRef(detail::Recorder &builder, std::uint32_t parameter, std::in_place_t) noexcept
        : _builder{&builder}, _parameter{parameter}, _context{builder.function_ptr()} {}
    [[nodiscard]] detail::Recorder &builder() const {
        return detail::require_recorder(
            _builder, _context, "acceleration structure proxy belongs to a different or expired recording context");
    }
    [[nodiscard]] std::uint32_t parameter() const {
        (void)builder();
        return _parameter;
    }
    [[nodiscard]] const AccelRef *operator->() const noexcept { return this; }

    template <detail::ResourceIndexArgument M = std::uint32_t>
    [[nodiscard]] Hit trace_closest(const Ray &ray, M &&mask = 0xffu,
                                    const std::source_location &where = std::source_location::current()) const {
        const auto location = SourceLocation::current(where);
        auto &owner = builder();
        const auto result = detail::record_trace(owner, _parameter, ray, std::forward<M>(mask), true, location);
        return Hit{
            detail::adopt_value<bool>(owner, result),
            detail::adopt_value<float>(owner, owner.trace_result(result, runes::TraceResultKind::distance, location)),
            detail::adopt_value<std::uint32_t>(
                owner, owner.trace_result(result, runes::TraceResultKind::instance_id, location)),
            detail::adopt_value<std::uint32_t>(
                owner, owner.trace_result(result, runes::TraceResultKind::primitive_id, location)),
            detail::adopt_value<float2>(owner,
                                        owner.trace_result(result, runes::TraceResultKind::barycentric, location))};
    }
    template <detail::ResourceIndexArgument M = std::uint32_t>
    [[nodiscard]] Bool occluded(const Ray &ray, M &&mask = 0xffu,
                                const std::source_location &where = std::source_location::current()) const {
        const auto location = SourceLocation::current(where);
        auto &owner = builder();
        const auto result = detail::record_trace(owner, _parameter, ray, std::forward<M>(mask), false, location);
        return detail::materialize<bool>(owner, result, location);
    }
};

template <detail::ResourceIndexArgument M = std::uint32_t>
[[nodiscard]] Hit trace_closest(const AccelRef &accel, const Ray &ray, M &&mask = 0xffu,
                                const std::source_location &where = std::source_location::current()) {
    return accel.trace_closest(ray, std::forward<M>(mask), where);
}

template <detail::ResourceIndexArgument M = std::uint32_t>
[[nodiscard]] Bool occluded(const AccelRef &accel, const Ray &ray, M &&mask = 0xffu,
                            const std::source_location &where = std::source_location::current()) {
    return accel.occluded(ray, std::forward<M>(mask), where);
}

} // namespace runes::dsl
