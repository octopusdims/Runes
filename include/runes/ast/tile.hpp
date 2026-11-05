#pragma once
#include <runes/ast/statement.hpp>
#include <expected>
#include <optional>

namespace runes::ast {
struct Function;
class FunctionBuilder;
} // namespace runes::ast

namespace runes::tile {
using ValueId = std::uint32_t;
using Shape = std::vector<std::uint32_t>;
enum class Op : std::uint8_t {
    splat,
    arange,
    unary,
    binary,
    intrinsic,
    reshape,
    transpose,
    load,
    store,
    sum,
    max,
    dot,
    local,
    assign,
    cast,
    select
};
// Tile values are separate from scalar/vector IR types. A blocked layout gives
// lane L elements L+s*group_size; reshapes/collectives redistribute through shared
// memory. The ordinary IR's one-to-four-lane type contract remains unchanged.
struct Node {
    Op op{};
    Shape shape;
    runes::Type element_type;
    std::vector<ValueId> operands;
    std::string detail;
    SourceLocation location;
    ValueId result{~0u};
    std::uint32_t parameter{~0u};
    ast::ExprId scalar{ast::invalid_expr};
    bool fp16_storage{};
    ast::BlockId block{};
    // Typed opcode, range start or reduction axis; detail is display text only.
    std::uint32_t code{};
    std::uint32_t group_size{};
    ast::ExprId base{ast::invalid_expr};
    bool collective{};
    // Preserve the scalar construction order when the translator inserts
    // scratch allocations and scalar expansion at this operation.
    std::uint32_t scalar_count{}, block_count{}, private_count{}, shared_count{};
    std::vector<std::uint32_t> statement_counts;
};
struct Function {
    std::vector<Node> nodes;
    std::vector<std::uint32_t> values;
    std::uint32_t group_size{};
    [[nodiscard]] std::string dump() const;
    [[nodiscard]] const Node &value(ValueId id) const { return nodes.at(values.at(id)); }
};
[[nodiscard]] ValueId append(ast::FunctionBuilder &, Node);
[[nodiscard]] std::expected<void, Error> validate(const ast::Function &);
struct NativeMatmul {
    std::uint32_t a{}, b{}, output{}, m{}, n{}, k{};
    bool relu{};
};
// Proves a complete, row-major FP16 dot (optionally followed by ReLU). Other
// dataflow, masks, layouts and control flow retain the general blocked lowering.
[[nodiscard]] std::optional<NativeMatmul> recognize_native_matmul(const Function &, const ast::Function &);
} // namespace runes::tile
