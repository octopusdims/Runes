#pragma once
#include <runes/ast/tile.hpp>
#include <runes/dsl/recorder.hpp>
#include <functional>

namespace runes::tile {
struct Storage {
    std::uint32_t registers{};
    std::uint32_t shared{~0u};
    bool fp16_exact{};
};
struct Value {
    ValueId id{};
    Shape shape;
    runes::Type type;
    // Reshape is a view: register contents and storage facts belong to the
    // allocation, rather than to the shape through which it is read.
    std::shared_ptr<Storage> storage;
};

// Incremental lowering allows language frontends to embed tiles in structured
// scalar control flow. Every inserted barrier is checked by entry finalization.
class Lowering {
    dsl::detail::Recorder &_builder;
    Function _ir;
    std::vector<Value> _values;
    std::uint32_t _group;
    SourceLocation _location;
    [[nodiscard]] ast::ExprId u32(std::uint32_t);
    [[nodiscard]] ast::ExprId index(std::uint32_t slot);
    [[nodiscard]] Value allocate(Op, Shape, runes::Type, std::vector<ValueId>, std::string = {});
    void compute(const Value &, const std::function<ast::ExprId(ast::ExprId, std::uint32_t)> &);
    void share(ValueId);
    [[nodiscard]] ast::ExprId read(ValueId, ast::ExprId, std::uint32_t, const Shape &);
    [[nodiscard]] ast::ExprId mapped_index(ast::ExprId, const Shape &, const Shape &);

  public:
    Lowering(dsl::detail::Recorder &builder, std::uint32_t group) : _builder{builder}, _group{group} {
        _ir.group_size = group;
    }
    void location(SourceLocation location) { _location = std::move(location); }
    [[nodiscard]] const Function &ir_function() const { return _ir; }
    [[nodiscard]] const Value &value(ValueId id) const { return _values.at(id); }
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
} // namespace runes::tile
