#pragma once

#include <array>
#include <cstdint>
#include <runes/core/program.hpp>
#include <runes/error.hpp>

namespace runes::ast {

using ExprId = std::uint32_t;

inline constexpr ExprId invalid_expr = ~ExprId{0};

enum class ExpressionKind : std::uint8_t {
    constant,
    local,
    unary,
    binary,
    cast,
    construct,
    extract,
    dispatch_id,
    dispatch_size,
    thread_id,
    threadgroup_id,
    threadgroup_size,
    stage_input,
    vertex_id,
    instance_id,
    buffer_size,
    buffer_read,
    uniform_read,
    texture_size,
    texture_read,
    texture_sample_level,
    private_read,
    shared_read,
    atomic_fetch_add,
    intrinsic,
    bitcast,
    trace_closest,
    trace_occluded,
    trace_result,
    subgroup_size,
    subgroup_lane_id,
    subgroup_sum,
    aggregate_extract,
    aggregate_insert,
};

struct Expression {
    ExprId id{invalid_expr};
    ExpressionKind kind{ExpressionKind::constant};
    Type type{};
    std::array<ExprId, 4> operands{invalid_expr, invalid_expr, invalid_expr, invalid_expr};
    std::array<std::uint32_t, 4> immediate{};
    std::uint32_t index{0};
    UnaryOp unary{UnaryOp::negate};
    BinaryOp binary{BinaryOp::add};
    IntrinsicOp intrinsic{IntrinsicOp::sqrt};
    // A local definition is initialized once per execution of its declaration.
    // A declaration inside a loop executes again on every iteration.
    bool immutable{false};
    SourceLocation location{};
};

} // namespace runes::ast
