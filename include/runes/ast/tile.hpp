#pragma once
#include <runes/ast/function.hpp>
#include <functional>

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
};
struct Function {
    std::vector<Node> nodes;
    std::uint32_t group_size{};
    [[nodiscard]] std::string dump() const;
};
struct NativeMatmul {
    std::uint32_t a{}, b{}, output{}, m{}, n{}, k{};
    bool relu{};
};
// Proves a complete, row-major FP16 dot (optionally followed by ReLU). Other
// dataflow, masks, layouts and control flow retain the general blocked lowering.
[[nodiscard]] std::optional<NativeMatmul> recognize_native_matmul(const Function &, const ast::Function &);
} // namespace runes::tile
