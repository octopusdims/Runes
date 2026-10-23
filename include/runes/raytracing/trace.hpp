#pragma once

#include <runes/raytracing/ray.hpp>
#include <runes/raytracing/hit.hpp>
#include <runes/dsl/operators.hpp>
#include <runes/raytracing/detail/trace.hpp>

namespace runes::dsl {

class AccelRef {
    detail::FunctionBuilder *_builder;
    std::uint32_t _parameter;
    std::weak_ptr<const ir::Function> _context;

  public:
    AccelRef(detail::FunctionBuilder &builder, std::uint32_t parameter, std::in_place_t) noexcept
        : _builder{&builder}, _parameter{parameter}, _context{builder.function_ptr()} {}
    [[nodiscard]] detail::FunctionBuilder &builder() const {
        auto *current = detail::FunctionBuilder::try_current();
        const auto context = _context.lock();
        if (!current || current != _builder || !context || context.get() != current->function_ptr().get()) {
            throw detail::BuildFailure{
                Error{.code = ErrorCode::invalid_program,
                      .message = "acceleration structure proxy belongs to a different or expired recording context"}};
        }
        return *_builder;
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
        const auto result = detail::record_trace(builder(), _parameter, ray, std::forward<M>(mask), true, location);
        auto &owner = builder();
        return Hit{
            detail::adopt_value<bool>(owner, result),
            detail::adopt_value<float>(owner, owner.trace_result(result, ir::TraceResultKind::distance, location)),
            detail::adopt_value<std::uint32_t>(owner,
                                               owner.trace_result(result, ir::TraceResultKind::instance_id, location)),
            detail::adopt_value<std::uint32_t>(owner,
                                               owner.trace_result(result, ir::TraceResultKind::primitive_id, location)),
            detail::adopt_value<float2>(owner, owner.trace_result(result, ir::TraceResultKind::barycentric, location))};
    }
    template <detail::ResourceIndexArgument M = std::uint32_t>
    [[nodiscard]] Bool occluded(const Ray &ray, M &&mask = 0xffu,
                                const std::source_location &where = std::source_location::current()) const {
        const auto location = SourceLocation::current(where);
        const auto result = detail::record_trace(builder(), _parameter, ray, std::forward<M>(mask), false, location);
        return detail::materialize<bool>(builder(), result, location);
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
