#include <runes/dsl/tile.hpp>
#include <algorithm>

namespace runes::tile {
Builder::Builder(dsl::detail::Recorder &builder, std::uint32_t group) : _builder{builder}, _group{group} {
    if (!group) throw ast::BuildFailure{Error{.message = "tile workgroup size must be positive"}};
}
ValueId Builder::emit(Node node) {
    node.location = _location;
    node.group_size = _group;
    const auto result = tile::append(_builder, std::move(node));
    // Infer from the layouts actually used, independently of builder order.
    auto &entry = _builder.ast::FunctionBuilder::function();
    entry.tiles.group_size = std::max(entry.tiles.group_size, _group);
    if (!entry.callable && entry.entry == EntryKind::compute &&
        (!entry.block_size || _builder._inferred_tile_block_size)) {
        entry.block_size = ThreadgroupSize::one(entry.tiles.group_size);
        _builder._inferred_tile_block_size = true;
    }
    return result;
}
ValueId Builder::splat(ast::ExprId scalar, Shape shape) {
    return emit({.op = Op::splat, .shape = std::move(shape), .scalar = scalar});
}
ValueId Builder::arange(std::uint32_t begin, std::uint32_t end) {
    if (end <= begin) throw ast::BuildFailure{Error{.message = "arange requires a nonempty static range"}};
    return emit({.op = Op::arange, .shape = {end - begin}, .code = begin});
}
ValueId Builder::unary(runes::UnaryOp op, ValueId input) {
    return emit({.op = Op::unary, .operands = {input}, .code = static_cast<std::uint32_t>(op)});
}
ValueId Builder::binary(runes::BinaryOp op, ValueId a, ValueId b) {
    return emit({.op = Op::binary, .operands = {a, b}, .code = static_cast<std::uint32_t>(op)});
}
ValueId Builder::intrinsic(runes::IntrinsicOp op, ValueId input) {
    return emit({.op = Op::intrinsic, .operands = {input}, .code = static_cast<std::uint32_t>(op)});
}
ValueId Builder::cast(ValueId input, Type type) {
    return emit({.op = Op::cast, .element_type = type, .operands = {input}});
}
ValueId Builder::select(ValueId condition, ValueId yes, ValueId no) {
    return emit({.op = Op::select, .operands = {condition, yes, no}});
}
ValueId Builder::reshape(ValueId input, Shape shape) {
    return emit({.op = Op::reshape, .shape = std::move(shape), .operands = {input}});
}
ValueId Builder::transpose(ValueId input) { return emit({.op = Op::transpose, .operands = {input}}); }
ValueId Builder::reduce(ValueId input, unsigned axis, bool maximum) {
    return emit({.op = maximum ? Op::max : Op::sum, .operands = {input}, .code = axis});
}
ValueId Builder::dot(ValueId a, ValueId b) { return emit({.op = Op::dot, .operands = {a, b}}); }
ValueId Builder::local(ValueId input) { return emit({.op = Op::local, .operands = {input}}); }
void Builder::assign(ValueId destination, ValueId source) {
    (void)emit({.op = Op::assign, .operands = {destination, source}});
}
ValueId Builder::load(ValueId offsets, ValueId mask, ast::ExprId other, std::uint32_t parameter, bool fp16,
                      ast::ExprId base) {
    return emit({.op = Op::load,
                 .operands = {offsets, mask},
                 .parameter = parameter,
                 .scalar = other,
                 .fp16_storage = fp16,
                 .base = base});
}
void Builder::store(ValueId offsets, ValueId values, ValueId mask, std::uint32_t parameter, ast::ExprId base) {
    (void)emit({.op = Op::store, .operands = {offsets, values, mask}, .parameter = parameter, .base = base});
}
} // namespace runes::tile
