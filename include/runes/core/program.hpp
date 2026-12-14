#pragma once

#include <runes/core/type.hpp>

namespace runes {

enum class ResourceAccess : std::uint8_t { read, write, read_write };
enum class ParameterKind : std::uint8_t { buffer, uniform, texture, sampler, acceleration_structure, value };

struct Parameter {
    std::string name;
    ParameterKind kind{ParameterKind::buffer};
    Type element_type{};
    ResourceAccess access{ResourceAccess::read};
    // Zero means an ordinary resource. A table has a fixed layout and a varying per-lane index.
    std::uint32_t texture_count{};
};

enum class UnaryOp : std::uint8_t { negate, logical_not, bit_not };
enum class IntrinsicOp : std::uint8_t {
    sqrt,
    sin,
    cos,
    floor,
    atan2,
    acos,
    exp,
    isfinite,
    pow,
    exp2,
    log2,
    fma,
    ordered_min,
    ordered_max,
    abs
};
[[nodiscard]] constexpr unsigned intrinsic_arity(IntrinsicOp op) noexcept {
    if (op > IntrinsicOp::abs) return 0u;
    if (op == IntrinsicOp::fma) return 3u;
    return op == IntrinsicOp::atan2 || op == IntrinsicOp::pow || op == IntrinsicOp::ordered_min ||
                   op == IntrinsicOp::ordered_max
               ? 2u
               : 1u;
}
enum class BinaryOp : std::uint8_t {
    add,
    subtract,
    multiply,
    divide,
    modulo,
    equal,
    not_equal,
    less,
    less_equal,
    greater,
    greater_equal,
    bit_and,
    bit_or,
    bit_xor,
    logical_and,
    logical_or,
    shift_left,
    shift_right,
};

enum class TraceResultKind : std::uint8_t { distance, instance_id, primitive_id, barycentric };

struct SharedAllocation {
    Type element_type{};
    std::uint32_t count{0};
    std::string name;
};

enum class EntryKind : std::uint8_t { compute, vertex, fragment };

} // namespace runes
