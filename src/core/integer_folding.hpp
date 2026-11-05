#pragma once

#include <runes/core/program.hpp>
#include <bit>
#include <optional>

namespace runes::detail {

// Integer arithmetic uses the IR's 32-bit wrapping and logical-shift rules.
// An erroneous operation supplies no fact; callers must retain its evaluation.
inline std::optional<std::uint32_t> integer_binary_word(BinaryOp op, ScalarKind input, std::uint32_t x,
                                                        std::uint32_t y) {
    if (input != ScalarKind::u32 && input != ScalarKind::i32 && input != ScalarKind::bool_) return {};
    const bool sign = input == ScalarKind::i32;
    if (input == ScalarKind::bool_) {
        x = x != 0;
        y = y != 0;
    }
    const auto sx = std::bit_cast<std::int32_t>(x), sy = std::bit_cast<std::int32_t>(y);
    switch (op) {
    case BinaryOp::add:
        return x + y;
    case BinaryOp::subtract:
        return x - y;
    case BinaryOp::multiply:
        return x * y;
    case BinaryOp::divide:
    case BinaryOp::modulo:
        if (!y || (sign && x == 0x80000000u && y == 0xffffffffu)) return {};
        if (sign) return std::bit_cast<std::uint32_t>(op == BinaryOp::divide ? sx / sy : sx % sy);
        return op == BinaryOp::divide ? x / y : x % y;
    case BinaryOp::equal:
        return x == y;
    case BinaryOp::not_equal:
        return x != y;
    case BinaryOp::less:
        return sign ? sx < sy : x < y;
    case BinaryOp::less_equal:
        return sign ? sx <= sy : x <= y;
    case BinaryOp::greater:
        return sign ? sx > sy : x > y;
    case BinaryOp::greater_equal:
        return sign ? sx >= sy : x >= y;
    case BinaryOp::bit_and:
        return x & y;
    case BinaryOp::bit_or:
        return x | y;
    case BinaryOp::bit_xor:
        return x ^ y;
    case BinaryOp::logical_and:
        return x != 0 && y != 0;
    case BinaryOp::logical_or:
        return x != 0 || y != 0;
    case BinaryOp::shift_left:
        return x << (y & 31u);
    case BinaryOp::shift_right:
        return x >> (y & 31u);
    }
    return {};
}

} // namespace runes::detail
