#include "value.hpp"
#include <bit>
#include <functional>

namespace runes::interpreter::internal {

template<typename Predicate>
[[nodiscard]] bool compare_typed(ir::ScalarKind kind, std::uint32_t lhs,
                                 std::uint32_t rhs, Predicate predicate) {
    switch (kind) {
        case ir::ScalarKind::i32:
            return predicate(std::bit_cast<std::int32_t>(lhs),
                             std::bit_cast<std::int32_t>(rhs));
        case ir::ScalarKind::u32: return predicate(lhs, rhs);
        case ir::ScalarKind::f32:
            return predicate(std::bit_cast<float>(lhs), std::bit_cast<float>(rhs));
        case ir::ScalarKind::bool_: return predicate(lhs != 0u, rhs != 0u);
        case ir::ScalarKind::void_: return false;
    }
    return false;
}

[[nodiscard]] std::expected<Value, Error>
apply_binary(const ir::Node &node, const Value &lhs, const Value &rhs) {
    Value result{.type = node.type};
    const auto input_type = lhs.type;
    const auto stride = input_type.column_stride();
    if (node.binary == ir::BinaryOp::multiply && input_type.is_matrix()) {
        const auto n = static_cast<std::size_t>(input_type.columns);
        for (std::size_t column = 0; column < n; ++column) {
            for (std::size_t row = 0; row < n; ++row) {
                float sum = 0.0f;
                for (std::size_t k = 0; k < n; ++k) {
                    const auto a = std::bit_cast<float>(lhs.words[k * stride + row]);
                    const auto b = std::bit_cast<float>(rhs.words[column * stride + k]);
                    sum += a * b;
                }
                result.words[column * stride + row] = std::bit_cast<std::uint32_t>(sum);
            }
        }
        return result;
    }
    for (std::size_t column = 0; column < input_type.columns; ++column) {
      for (std::size_t row = 0; row < input_type.lanes; ++row) {
        const auto lane = column * stride + row;
        const auto a = lhs.words[lane];
        const auto b = rhs.words[lane];
#ifndef NDEBUG
        if (input_type.is_integer() &&
            (node.binary == ir::BinaryOp::divide || node.binary == ir::BinaryOp::modulo)) {
            if (b == 0u) {
                return std::unexpected(node_error(
                    ErrorCode::execution_failed,
                    node.binary == ir::BinaryOp::divide ? "integer division by zero"
                                                       : "integer modulo by zero", node));
            }
            if (input_type.scalar == ir::ScalarKind::i32 &&
                a == 0x80000000u && b == 0xffffffffu) {
                return std::unexpected(node_error(
                    ErrorCode::execution_failed, "signed integer division or modulo overflows i32", node));
            }
        }
#endif
        switch (node.binary) {
            case ir::BinaryOp::shift_left: result.words[lane] = a << (b & 31u); break;
            case ir::BinaryOp::shift_right: result.words[lane] = a >> (b & 31u); break;
            case ir::BinaryOp::add:
                if (input_type.scalar == ir::ScalarKind::f32) {
                    result.words[lane] = std::bit_cast<std::uint32_t>(
                        std::bit_cast<float>(a) + std::bit_cast<float>(b));
                } else { result.words[lane] = a + b; }
                break;
            case ir::BinaryOp::subtract:
                if (input_type.scalar == ir::ScalarKind::f32) {
                    result.words[lane] = std::bit_cast<std::uint32_t>(
                        std::bit_cast<float>(a) - std::bit_cast<float>(b));
                } else { result.words[lane] = a - b; }
                break;
            case ir::BinaryOp::multiply:
                if (input_type.scalar == ir::ScalarKind::f32) {
                    result.words[lane] = std::bit_cast<std::uint32_t>(
                        std::bit_cast<float>(a) * std::bit_cast<float>(b));
                } else { result.words[lane] = a * b; }
                break;
            case ir::BinaryOp::divide:
                if (input_type.scalar == ir::ScalarKind::f32) {
                    result.words[lane] = std::bit_cast<std::uint32_t>(
                        std::bit_cast<float>(a) / std::bit_cast<float>(b));
                } else if (input_type.scalar == ir::ScalarKind::i32) {
                    result.words[lane] = std::bit_cast<std::uint32_t>(
                        std::bit_cast<std::int32_t>(a) / std::bit_cast<std::int32_t>(b));
                } else { result.words[lane] = a / b; }
                break;
            case ir::BinaryOp::modulo:
                if (input_type.scalar == ir::ScalarKind::i32) {
                    result.words[lane] = std::bit_cast<std::uint32_t>(
                        std::bit_cast<std::int32_t>(a) % std::bit_cast<std::int32_t>(b));
                } else { result.words[lane] = a % b; }
                break;
            case ir::BinaryOp::equal:
                result.words[lane] = compare_typed(input_type.scalar, a, b,
                                                    std::equal_to<>{}) ? 1u : 0u;
                break;
            case ir::BinaryOp::not_equal:
                result.words[lane] = compare_typed(input_type.scalar, a, b,
                                                    std::not_equal_to<>{}) ? 1u : 0u;
                break;
            case ir::BinaryOp::less:
                result.words[lane] = compare_typed(input_type.scalar, a, b,
                                                    std::less<>{}) ? 1u : 0u;
                break;
            case ir::BinaryOp::less_equal:
                result.words[lane] = compare_typed(input_type.scalar, a, b,
                                                    std::less_equal<>{}) ? 1u : 0u;
                break;
            case ir::BinaryOp::greater:
                result.words[lane] = compare_typed(input_type.scalar, a, b,
                                                    std::greater<>{}) ? 1u : 0u;
                break;
            case ir::BinaryOp::greater_equal:
                result.words[lane] = compare_typed(input_type.scalar, a, b,
                                                    std::greater_equal<>{}) ? 1u : 0u;
                break;
            case ir::BinaryOp::bit_and: result.words[lane] = a & b; break;
            case ir::BinaryOp::bit_or: result.words[lane] = a | b; break;
            case ir::BinaryOp::bit_xor: result.words[lane] = a ^ b; break;
            case ir::BinaryOp::logical_and:
                result.words[lane] = (a != 0u && b != 0u) ? 1u : 0u;
                break;
            case ir::BinaryOp::logical_or:
                result.words[lane] = (a != 0u || b != 0u) ? 1u : 0u;
                break;
        }
      }
    }
    return result;
}

} // namespace runes::interpreter::internal
