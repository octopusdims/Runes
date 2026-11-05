#pragma once

#include <vector>
#include <runes/ast/expression.hpp>

namespace runes::ast {

using BlockId = std::uint32_t;
inline constexpr BlockId invalid_block = ~BlockId{0};

enum class StatementKind : std::uint8_t {
    declare_local,
    assign_local,
    buffer_write,
    texture_write,
    private_write,
    shared_write,
    set_position,
    set_varying,
    set_color,
    if_,
    for_,
    while_,
    loop,
    break_,
    continue_,
    return_,
    barrier,
    expression,
    tile_dot,
    call,
    return_values,
    tile,
};

// for_ operands are {induction local, begin, end, step}. Begin initializes the
// local once; each test reads the current local/end and each increment reads
// the current local/step. Frontends snapshot bounds when value semantics apply.
struct Statement {
    StatementKind kind{StatementKind::expression};
    std::array<ExprId, 4> operands{invalid_expr, invalid_expr, invalid_expr, invalid_expr};
    BlockId body{invalid_block};
    BlockId else_body{invalid_block};
    std::uint32_t index{0};
    std::uint32_t byte_offset{0};
    // A finite dispatch candidate is part of its if statement, not a side table.
    ExprId dispatch_selector{invalid_expr};
    std::uint32_t dispatch_tag{};
    SourceLocation location{};
};

struct Block {
    BlockId id{invalid_block};
    std::vector<Statement> statements;
};

} // namespace runes::ast
