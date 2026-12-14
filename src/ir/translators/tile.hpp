#pragma once
#include <runes/ast/tile.hpp>
#include <runes/ast/function_builder.hpp>
#include <functional>

namespace runes::ir::detail {
using tile::ValueId;
using tile::Shape;
using tile::Op;
struct TileStorage {
    std::uint32_t registers{};
    std::uint32_t shared{~0u};
    bool fp16_exact{};
};
struct TileValue {
    ValueId id{};
    Shape shape;
    runes::Type type;
    // Reshape is a view: register contents and storage facts belong to the
    // allocation, rather than to the shape through which it is read.
    std::shared_ptr<TileStorage> storage;
};

// Scalar expansion runs at the recorded operation's structural position.
// Entry finalization validates every inserted barrier and storage access.
class TileExpansion {
    ast::FunctionBuilder &_builder;
    tile::Function _ir;
    std::vector<TileValue> _values;
    std::uint32_t _group;
    SourceLocation _location;
    [[nodiscard]] ast::ExprId u32(std::uint32_t);
    [[nodiscard]] ast::ExprId index(std::uint32_t slot);
    [[nodiscard]] ast::ExprId active(ast::ExprId flat, std::uint32_t slot, std::uint32_t size);
    [[nodiscard]] TileValue allocate(Op, Shape, runes::Type, std::vector<ValueId>, std::string = {});
    void compute(const TileValue &, const std::function<ast::ExprId(ast::ExprId, std::uint32_t)> &);
    void share(ValueId);
    [[nodiscard]] ast::ExprId read(ValueId, ast::ExprId, std::uint32_t, const Shape &);
    [[nodiscard]] ast::ExprId mapped_index(ast::ExprId, const Shape &, const Shape &);

  public:
    TileExpansion(ast::FunctionBuilder &builder, std::uint32_t group) : _builder{builder}, _group{group} {
        _ir.group_size = group;
    }
    void location(SourceLocation location) { _location = std::move(location); }
    [[nodiscard]] const tile::Function &ir_function() const { return _ir; }
    [[nodiscard]] const TileValue &value(ValueId id) const { return _values.at(id); }
    [[nodiscard]] ValueId splat(ast::ExprId, Shape);
    [[nodiscard]] ValueId arange(std::uint32_t begin, std::uint32_t end);
    [[nodiscard]] ValueId unary(runes::UnaryOp, ValueId);
    [[nodiscard]] ValueId binary(runes::BinaryOp, ValueId, ValueId);
    [[nodiscard]] ValueId intrinsic(runes::IntrinsicOp, ValueId);
    [[nodiscard]] ValueId cast(ValueId, runes::Type);
    [[nodiscard]] ValueId select(ValueId condition, ValueId yes, ValueId no);
    [[nodiscard]] ValueId reshape(ValueId, Shape);
    [[nodiscard]] ValueId transpose(ValueId);
    [[nodiscard]] ValueId reduce(ValueId, unsigned axis, bool maximum);
    [[nodiscard]] ValueId dot(ValueId, ValueId);
    [[nodiscard]] ValueId local(ValueId);
    void assign(ValueId destination, ValueId source);
    [[nodiscard]] ValueId load(ValueId offsets, ValueId mask, ast::ExprId other, runes::Type type,
                               const std::function<ast::ExprId(ast::ExprId)> &read, std::uint32_t parameter = ~0u,
                               bool fp16_storage = false);
    void store(ValueId offsets, ValueId values, ValueId mask,
               const std::function<void(ast::ExprId, ast::ExprId)> &write, std::uint32_t parameter = ~0u);
};
[[nodiscard]] std::shared_ptr<const ast::Function> expand_tiles(const std::shared_ptr<const ast::Function> &);
} // namespace runes::ir::detail
