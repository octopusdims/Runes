#pragma once
#include <runes/ast/tile.hpp>
#include <runes/dsl/recorder.hpp>

namespace runes::tile {
// Record symbolic Tile operations. Scratch storage, collectives and scalar
// instructions are introduced only by ASTToIR.
class Builder {
    dsl::detail::Recorder &_builder;
    std::uint32_t _group;
    SourceLocation _location;
    [[nodiscard]] ValueId emit(Node);

  public:
    Builder(dsl::detail::Recorder &, std::uint32_t group);
    void location(SourceLocation location) { _location = std::move(location); }
    [[nodiscard]] const Function &function() const { return _builder.function().tiles; }
    [[nodiscard]] const Node &value(ValueId id) const { return function().value(id); }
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
    [[nodiscard]] ValueId load(ValueId offsets, ValueId mask, ast::ExprId other, std::uint32_t parameter,
                               bool fp16_storage = false, ast::ExprId base = ast::invalid_expr);
    void store(ValueId offsets, ValueId values, ValueId mask, std::uint32_t parameter,
               ast::ExprId base = ast::invalid_expr);
};
} // namespace runes::tile
