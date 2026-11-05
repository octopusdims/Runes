#pragma once

#include <runes/dsl/var.hpp>

namespace runes::dsl {

// Advanced native compute primitives. Query per-operation ComputeFeatures
// before selecting them; host backends do not emulate native subgroups.
[[nodiscard]] inline UInt subgroup_size(const std::source_location &where = std::source_location::current()) {
    auto &builder = detail::Recorder::current();
    return detail::adopt_value<std::uint32_t>(
        builder, builder.builtin(ast::ExpressionKind::subgroup_size, 0, SourceLocation::current(where)));
}
[[nodiscard]] inline UInt
subgroup_lane_id(const std::source_location &where = std::source_location::current()) {
    auto &builder = detail::Recorder::current();
    return detail::adopt_value<std::uint32_t>(
        builder, builder.builtin(ast::ExpressionKind::subgroup_lane_id, 0, SourceLocation::current(where)));
}

// Sum participating invocations in the native subgroup. Backend reduction order
// may reassociate FP32 addition. Must execute in provably workgroup-uniform
// control flow; dispatch must use complete threadgroups. Pad/mask data accesses
// with neutral values instead of conditionally executing this operation.
[[nodiscard]] inline Float subgroup_sum(Float value,
                                        const std::source_location &where = std::source_location::current()) {
    auto &builder = detail::Recorder::current();
    const auto location = SourceLocation::current(where);
    const auto id = builder.append_node(
        ast::Expression{.kind = ast::ExpressionKind::subgroup_sum,
                        .type = runes::type_of<float>(),
                        .operands = {value.node(), ast::invalid_expr, ast::invalid_expr, ast::invalid_expr},
                        .location = location});
    builder.append_statement(ast::Statement{.kind = ast::StatementKind::expression,
                                            .operands = {id, ast::invalid_expr, ast::invalid_expr, ast::invalid_expr},
                                            .location = location});
    return detail::adopt_value<float>(builder, id);
}

} // namespace runes::dsl

namespace runes {
using dsl::subgroup_lane_id;
using dsl::subgroup_size;
using dsl::subgroup_sum;
} // namespace runes
