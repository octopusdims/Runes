#include "tile.hpp"
#include <algorithm>
#include <limits>
#include <sstream>
#include <bit>

namespace runes::ir::detail {
namespace {
template <class T> std::array<std::uint32_t, 4> literal_words(T value) {
    return {std::bit_cast<std::uint32_t>(value), 0, 0, 0};
}
std::uint32_t count(const Shape &shape) {
    if (shape.size() > 2) throw ast::BuildFailure{Error{.message = "tiles support at most two dimensions"}};
    std::uint64_t size = 1;
    for (auto extent : shape) {
        if (!extent || extent > 65536 || size > 65536 / extent)
            throw ast::BuildFailure{Error{.message = "tile extents must be positive and fit the 65536-element limit"}};
        size *= extent;
    }
    return static_cast<std::uint32_t>(size);
}
Shape broadcast(Shape a, Shape b) {
    const auto rank = std::max(a.size(), b.size());
    a.insert(a.begin(), rank - a.size(), 1);
    b.insert(b.begin(), rank - b.size(), 1);
    for (std::size_t i = 0; i < rank; ++i) {
        if (a[i] != b[i] && a[i] != 1 && b[i] != 1)
            throw ast::BuildFailure{Error{.message = "tile shapes do not broadcast"}};
        a[i] = std::max(a[i], b[i]);
    }
    return a;
}
} // namespace
ast::ExprId TileExpansion::u32(std::uint32_t n) {
    return _builder.literal(runes::type_of<std::uint32_t>(), {n, 0, 0, 0}, _location);
}
ast::ExprId TileExpansion::index(std::uint32_t slot) {
    return _builder.binary(runes::BinaryOp::add, _builder.builtin(ast::ExpressionKind::thread_id, 0, _location),
                           u32(slot * _group), runes::type_of<std::uint32_t>(), _location);
}
ast::ExprId TileExpansion::active(ast::ExprId flat, std::uint32_t slot, std::uint32_t size) {
    // A wider physical block must not let extra lanes process the next slot.
    const auto end = std::min(size, (slot + 1) * _group);
    return _builder.binary(runes::BinaryOp::less, flat, u32(end), runes::type_of<bool>(), _location);
}
TileValue TileExpansion::allocate(Op op, Shape shape, runes::Type type, std::vector<ValueId> inputs,
                                  std::string detail) {
    const auto size = count(shape);
    if (!_group) throw ast::BuildFailure{Error{.message = "tile workgroup size must be positive"}};
    const auto id = static_cast<ValueId>(_values.size());
    auto allocation = _builder.add_private(type, (size + _group - 1) / _group, "tile" + std::to_string(id));
    _ir.nodes.push_back({op, shape, type, std::move(inputs), std::move(detail), _location, id});
    _ir.nodes.back().block = _builder.current_block();
    TileValue value{id, std::move(shape), type, std::make_shared<TileStorage>(TileStorage{allocation})};
    _values.push_back(value);
    return value;
}
void TileExpansion::compute(const TileValue &value,
                            const std::function<ast::ExprId(ast::ExprId, std::uint32_t)> &expression) {
    const auto size = count(value.shape);
    for (std::uint32_t slot = 0; slot < (size + _group - 1) / _group; ++slot) {
        auto flat = index(slot);
        auto block = _builder.create_block();
        auto condition = active(flat, slot, size);
        _builder.append_statement(
            {.kind = ast::StatementKind::if_, .operands = {condition}, .body = block, .location = _location});
        _builder.push_block(block);
        _builder.private_write(value.storage->registers, u32(slot), expression(flat, slot), _location);
        _builder.pop_block();
    }
}
void TileExpansion::share(ValueId id) {
    const auto size = count(_values[id].shape);
    auto value = _values[id];
    if (value.storage->shared == ~0u)
        value.storage->shared = _builder.add_shared(value.type, size, "tile_shared" + std::to_string(id));
    // Even the first lexical use can be revisited by a loop. Finish readers
    // from the previous dynamic use before any lane overwrites the scratch.
    _builder.barrier(_location);
    const auto shared = value.storage->shared;
    // Refill at the use site. A collective can run repeatedly inside a loop,
    // after writes through any reshape view of the same registers.
    compute(value, [&](auto flat, auto slot) {
        auto scalar = _builder.private_read(value.storage->registers, u32(slot), value.type, _location);
        _builder.shared_write(shared, flat, scalar, _location);
        return scalar;
    });
    _builder.barrier(_location);
}
ast::ExprId TileExpansion::mapped_index(ast::ExprId flat, const Shape &source, const Shape &destination) {
    if (source == destination) return flat;
    auto result = u32(0);
    std::uint32_t destination_stride = 1, source_stride = 1;
    for (std::size_t d = 0; d < destination.size(); ++d) {
        const auto target_extent = destination[destination.size() - 1 - d];
        const auto extent = d < source.size() ? source[source.size() - 1 - d] : 1;
        if (extent != 1) {
            auto coordinate = _builder.binary(runes::BinaryOp::divide, flat, u32(destination_stride),
                                              runes::type_of<std::uint32_t>(), _location);
            coordinate = _builder.binary(runes::BinaryOp::modulo, coordinate, u32(target_extent),
                                         runes::type_of<std::uint32_t>(), _location);
            auto term = _builder.binary(runes::BinaryOp::multiply, coordinate, u32(source_stride),
                                        runes::type_of<std::uint32_t>(), _location);
            result = _builder.binary(runes::BinaryOp::add, result, term, runes::type_of<std::uint32_t>(), _location);
        }
        destination_stride *= target_extent;
        source_stride *= extent;
    }
    return result;
}
ast::ExprId TileExpansion::read(ValueId id, ast::ExprId flat, std::uint32_t slot, const Shape &shape) {
    const auto &value = _values.at(id);
    if (value.shape == shape) return _builder.private_read(value.storage->registers, u32(slot), value.type, _location);
    return _builder.shared_read(value.storage->shared, mapped_index(flat, value.shape, shape), value.type, _location);
}
ValueId TileExpansion::splat(ast::ExprId scalar, Shape shape) {
    auto value = allocate(Op::splat, std::move(shape), _builder.function().node(scalar).type, {},
                          "scalar=" + std::to_string(scalar));
    _ir.nodes.back().scalar = scalar;
    compute(value, [&](auto, auto) { return scalar; });
    return value.id;
}
ValueId TileExpansion::arange(std::uint32_t begin, std::uint32_t end) {
    if (end <= begin) throw ast::BuildFailure{Error{.message = "arange requires a nonempty static range"}};
    auto value = allocate(Op::arange, {end - begin}, runes::type_of<std::uint32_t>(), {}, std::to_string(begin));
    compute(value, [&](auto flat, auto) {
        return _builder.binary(runes::BinaryOp::add, flat, u32(begin), value.type, _location);
    });
    return value.id;
}
ValueId TileExpansion::unary(runes::UnaryOp op, ValueId input) {
    const auto source = _values.at(input);
    auto value = allocate(Op::unary, source.shape, source.type, {input}, std::to_string(static_cast<unsigned>(op)));
    compute(value, [&](auto flat, auto slot) {
        return _builder.unary(op, read(input, flat, slot, value.shape), value.type, _location);
    });
    return value.id;
}
ValueId TileExpansion::binary(runes::BinaryOp op, ValueId a, ValueId b) {
    auto shape = broadcast(_values.at(a).shape, _values.at(b).shape);
    const auto type_a = _values[a].type, type_b = _values[b].type;
    auto arithmetic = type_a.scalar == runes::ScalarKind::f32 || type_b.scalar == runes::ScalarKind::f32
                          ? runes::type_of<float>()
                      : type_a.scalar == runes::ScalarKind::i32 || type_b.scalar == runes::ScalarKind::i32
                          ? runes::type_of<std::int32_t>()
                          : type_a;
    const auto comparison = op >= runes::BinaryOp::equal && op <= runes::BinaryOp::greater_equal;
    auto type = comparison || op == runes::BinaryOp::logical_and || op == runes::BinaryOp::logical_or
                    ? runes::type_of<bool>()
                    : arithmetic;
    if (_values[a].shape != shape) share(a);
    if (_values[b].shape != shape) share(b);
    auto value = allocate(Op::binary, shape, type, {a, b}, std::to_string(static_cast<unsigned>(op)));
    compute(value, [&](auto flat, auto slot) {
        auto lhs = read(a, flat, slot, shape), rhs = read(b, flat, slot, shape);
        if (type_a != arithmetic) lhs = _builder.cast(lhs, arithmetic, _location);
        if (type_b != arithmetic) rhs = _builder.cast(rhs, arithmetic, _location);
        return _builder.binary(op, lhs, rhs, type, _location);
    });
    return value.id;
}
ValueId TileExpansion::intrinsic(runes::IntrinsicOp op, ValueId input) {
    const auto source = _values.at(input);
    auto value = allocate(Op::intrinsic, source.shape, source.type, {input}, std::to_string(static_cast<unsigned>(op)));
    compute(value, [&](auto flat, auto slot) {
        return _builder.intrinsic(
            op, {read(input, flat, slot, source.shape), ast::invalid_expr, ast::invalid_expr, ast::invalid_expr},
            source.type, _location);
    });
    return value.id;
}
ValueId TileExpansion::cast(ValueId input, runes::Type type) {
    const auto source = _values.at(input);
    auto value = allocate(Op::cast, source.shape, type, {input});
    _values[value.id].storage->fp16_exact = source.storage->fp16_exact && type == source.type;
    compute(value, [&](auto flat, auto slot) {
        return _builder.cast(read(input, flat, slot, source.shape), type, _location);
    });
    return value.id;
}
ValueId TileExpansion::select(ValueId condition, ValueId yes, ValueId no) {
    if (_values.at(condition).type != runes::type_of<bool>())
        throw ast::BuildFailure{Error{.message = "tile select condition must be boolean"}};
    auto shape = broadcast(broadcast(_values.at(yes).shape, _values.at(no).shape), _values.at(condition).shape);
    auto type =
        _values[yes].type.scalar == runes::ScalarKind::f32 || _values[no].type.scalar == runes::ScalarKind::f32
            ? runes::type_of<float>()
        : _values[yes].type.scalar == runes::ScalarKind::i32 || _values[no].type.scalar == runes::ScalarKind::i32
            ? runes::type_of<std::int32_t>()
            : _values[yes].type;
    for (auto id : {condition, yes, no})
        if (_values[id].shape != shape) share(id);
    auto value = allocate(Op::select, shape, type, {condition, yes, no});
    compute(value, [&](auto flat, auto slot) {
        auto initial = _builder.cast(read(no, flat, slot, shape), type, _location);
        auto result = _builder.local(type, initial, _location);
        auto block = _builder.create_block();
        _builder.append_statement({.kind = ast::StatementKind::if_,
                                   .operands = {read(condition, flat, slot, shape)},
                                   .body = block,
                                   .location = _location});
        _builder.push_block(block);
        _builder.assign(result, _builder.cast(read(yes, flat, slot, shape), type, _location), _location);
        _builder.pop_block();
        return result;
    });
    return value.id;
}
ValueId TileExpansion::reshape(ValueId input, Shape shape) {
    if (count(shape) != count(_values.at(input).shape))
        throw ast::BuildFailure{Error{.message = "tile reshape changes element count"}};
    auto value = _values.at(input);
    value.id = static_cast<ValueId>(_values.size());
    value.shape = shape;
    _ir.nodes.push_back({Op::reshape, shape, value.type, {input}, {}, _location, value.id});
    _ir.nodes.back().block = _builder.current_block();
    _values.push_back(value);
    return value.id;
}
ValueId TileExpansion::transpose(ValueId input) {
    const auto source = _values.at(input);
    if (source.shape.size() != 2) throw ast::BuildFailure{Error{.message = "tile transpose requires two dimensions"}};
    share(input);
    auto value = allocate(Op::transpose, {source.shape[1], source.shape[0]}, source.type, {input});
    _values[value.id].storage->fp16_exact = source.storage->fp16_exact;
    compute(value, [&](auto flat, auto) {
        auto row = _builder.binary(runes::BinaryOp::divide, flat, u32(value.shape[1]), runes::type_of<std::uint32_t>(),
                                   _location);
        auto col = _builder.binary(runes::BinaryOp::modulo, flat, u32(value.shape[1]), runes::type_of<std::uint32_t>(),
                                   _location);
        auto offset = _builder.binary(runes::BinaryOp::add,
                                      _builder.binary(runes::BinaryOp::multiply, col, u32(source.shape[1]),
                                                      runes::type_of<std::uint32_t>(), _location),
                                      row, runes::type_of<std::uint32_t>(), _location);
        return _builder.shared_read(_values[input].storage->shared, offset, source.type, _location);
    });
    return value.id;
}
ValueId TileExpansion::reduce(ValueId input, unsigned axis, bool maximum) {
    const auto source = _values.at(input);
    if (axis >= source.shape.size()) throw ast::BuildFailure{Error{.message = "tile reduction axis out of range"}};
    share(input);
    auto shape = source.shape;
    shape.erase(shape.begin() + axis);
    auto value = allocate(maximum ? Op::max : Op::sum, shape, source.type, {input}, "axis=" + std::to_string(axis));
    compute(value, [&](auto flat, auto) {
        const auto initial =
            source.type.scalar == runes::ScalarKind::f32
                ? _builder.literal(source.type, literal_words(maximum ? -std::numeric_limits<float>::infinity() : 0.f),
                                   _location)
            : source.type.scalar == runes::ScalarKind::i32
                ? _builder.literal(source.type, literal_words(maximum ? std::numeric_limits<std::int32_t>::min() : 0),
                                   _location)
                : u32(0);
        auto accumulator = _builder.local(source.type, initial, _location);
        auto loop = _builder.append_node(
            {.kind = ast::ExpressionKind::local, .type = runes::type_of<std::uint32_t>(), .location = _location});
        auto block = _builder.create_block();
        _builder.append_statement({.kind = ast::StatementKind::for_,
                                   .operands = {loop, u32(0), u32(source.shape[axis]), u32(1)},
                                   .body = block,
                                   .location = _location});
        _builder.push_block(block);
        ast::ExprId offset = loop;
        if (source.shape.size() == 2) {
            auto row = axis == 0 ? loop : flat, col = axis == 0 ? flat : loop;
            offset = _builder.binary(runes::BinaryOp::add,
                                     _builder.binary(runes::BinaryOp::multiply, row, u32(source.shape[1]),
                                                     runes::type_of<std::uint32_t>(), _location),
                                     col, runes::type_of<std::uint32_t>(), _location);
        }
        auto element = _builder.shared_read(_values[input].storage->shared, offset, source.type, _location);
        if (!maximum)
            _builder.assign(accumulator,
                            _builder.binary(runes::BinaryOp::add, accumulator, element, source.type, _location),
                            _location);
        else {
            auto branch = _builder.create_block();
            auto condition =
                _builder.binary(runes::BinaryOp::greater, element, accumulator, runes::type_of<bool>(), _location);
            if (source.type.scalar == runes::ScalarKind::f32) {
                const auto nan =
                    _builder.binary(runes::BinaryOp::not_equal, element, element, runes::type_of<bool>(), _location);
                condition =
                    _builder.binary(runes::BinaryOp::logical_or, condition, nan, runes::type_of<bool>(), _location);
            }
            _builder.append_statement(
                {.kind = ast::StatementKind::if_, .operands = {condition}, .body = branch, .location = _location});
            _builder.push_block(branch);
            _builder.assign(accumulator, element, _location);
            _builder.pop_block();
        }
        _builder.pop_block();
        return accumulator;
    });
    return value.id;
}
ValueId TileExpansion::dot(ValueId a, ValueId b) {
    const auto lhs = _values.at(a), rhs = _values.at(b);
    if (lhs.shape.size() != 2 || rhs.shape.size() != 2 || lhs.shape[1] != rhs.shape[0] ||
        lhs.type != runes::type_of<float>() || rhs.type != runes::type_of<float>())
        throw ast::BuildFailure{Error{.message = "tile dot requires compatible rank-two FP32 compute tiles"}};
    share(a);
    share(b);
    auto value = allocate(Op::dot, {lhs.shape[0], rhs.shape[1]}, runes::type_of<float>(), {a, b}, "fp32 accumulator");
    auto fallback = _builder.create_block();
    auto &function = _builder.function();
    auto index = static_cast<std::uint32_t>(function.tile_dots.size());
    function.tile_dots.push_back({_values[a].storage->shared, _values[b].storage->shared, value.storage->registers,
                                  lhs.shape[0], rhs.shape[1], lhs.shape[1], _group,
                                  lhs.storage->fp16_exact && rhs.storage->fp16_exact});
    _builder.append_statement(
        {.kind = ast::StatementKind::tile_dot, .body = fallback, .index = index, .location = _location});
    _builder.push_block(fallback);
    compute(value, [&](auto flat, auto) {
        auto zero = _builder.literal(runes::type_of<float>(), {}, _location);
        auto accumulator = _builder.local(runes::type_of<float>(), zero, _location);
        auto k = _builder.append_node(
            {.kind = ast::ExpressionKind::local, .type = runes::type_of<std::uint32_t>(), .location = _location});
        auto row = _builder.binary(runes::BinaryOp::divide, flat, u32(rhs.shape[1]), runes::type_of<std::uint32_t>(),
                                   _location);
        auto col = _builder.binary(runes::BinaryOp::modulo, flat, u32(rhs.shape[1]), runes::type_of<std::uint32_t>(),
                                   _location);
        auto block = _builder.create_block();
        _builder.append_statement({.kind = ast::StatementKind::for_,
                                   .operands = {k, u32(0), u32(lhs.shape[1]), u32(1)},
                                   .body = block,
                                   .location = _location});
        _builder.push_block(block);
        auto ai = _builder.binary(runes::BinaryOp::add,
                                  _builder.binary(runes::BinaryOp::multiply, row, u32(lhs.shape[1]),
                                                  runes::type_of<std::uint32_t>(), _location),
                                  k, runes::type_of<std::uint32_t>(), _location);
        auto bi = _builder.binary(runes::BinaryOp::add,
                                  _builder.binary(runes::BinaryOp::multiply, k, u32(rhs.shape[1]),
                                                  runes::type_of<std::uint32_t>(), _location),
                                  col, runes::type_of<std::uint32_t>(), _location);
        auto av = _builder.shared_read(_values[a].storage->shared, ai, runes::type_of<float>(), _location);
        auto bv = _builder.shared_read(_values[b].storage->shared, bi, runes::type_of<float>(), _location);
        auto product = _builder.binary(runes::BinaryOp::multiply, av, bv, runes::type_of<float>(), _location);
        _builder.assign(accumulator,
                        _builder.binary(runes::BinaryOp::add, accumulator, product, runes::type_of<float>(), _location),
                        _location);
        _builder.pop_block();
        return accumulator;
    });
    _builder.pop_block();
    return value.id;
}
ValueId TileExpansion::local(ValueId source) {
    auto input = _values.at(source);
    auto value = allocate(Op::local, input.shape, input.type, {source});
    assign(value.id, source);
    _values[value.id].storage->fp16_exact = input.storage->fp16_exact;
    return value.id;
}
void TileExpansion::assign(ValueId destination, ValueId source) {
    auto output = _values.at(destination), input = _values.at(source);
    if (output.shape != input.shape || output.type != input.type)
        throw ast::BuildFailure{Error{.message = "tile assignment changes type or shape"}};
    compute(output, [&](auto flat, auto slot) { return read(source, flat, slot, output.shape); });
    _values[destination].storage->fp16_exact = output.storage->fp16_exact && input.storage->fp16_exact;
    _ir.nodes.push_back({Op::assign, output.shape, output.type, {destination, source}, {}, _location});
    _ir.nodes.back().block = _builder.current_block();
}
ValueId TileExpansion::load(ValueId offsets, ValueId mask, ast::ExprId other, runes::Type type,
                            const std::function<ast::ExprId(ast::ExprId)> &reader, std::uint32_t parameter,
                            bool fp16_storage) {
    auto shape = broadcast(_values.at(offsets).shape, _values.at(mask).shape);
    if (_values[offsets].shape != shape) share(offsets);
    if (_values[mask].shape != shape) share(mask);
    auto value = allocate(Op::load, shape, type, {offsets, mask});
    _ir.nodes.back().parameter = parameter;
    _ir.nodes.back().fp16_storage = fp16_storage;
    const auto &fill = _builder.function().node(other);
    _values[value.id].storage->fp16_exact =
        fp16_storage && fill.kind == ast::ExpressionKind::constant && (fill.immediate[0] & 0x7fffffff) == 0;
    compute(value, [&](auto flat, auto slot) {
        auto result = _builder.local(type, other, _location);
        auto block = _builder.create_block();
        _builder.append_statement({.kind = ast::StatementKind::if_,
                                   .operands = {read(mask, flat, slot, shape)},
                                   .body = block,
                                   .location = _location});
        _builder.push_block(block);
        auto offset = _builder.cast(read(offsets, flat, slot, shape), runes::type_of<std::uint32_t>(), _location);
        _builder.assign(result, reader(offset), _location);
        _builder.pop_block();
        return result;
    });
    return value.id;
}
void TileExpansion::store(ValueId offsets, ValueId values, ValueId mask,
                          const std::function<void(ast::ExprId, ast::ExprId)> &writer, std::uint32_t parameter) {
    auto shape = broadcast(broadcast(_values.at(offsets).shape, _values.at(values).shape), _values.at(mask).shape);
    for (auto id : {offsets, values, mask})
        if (_values[id].shape != shape) share(id);
    const auto output = _values.at(values);
    const auto size = count(shape);
    for (std::uint32_t slot = 0; slot < (size + _group - 1) / _group; ++slot) {
        auto flat = index(slot), block = _builder.create_block();
        auto tail = active(flat, slot, size);
        _builder.append_statement(
            {.kind = ast::StatementKind::if_, .operands = {tail}, .body = block, .location = _location});
        _builder.push_block(block);
        auto masked = _builder.create_block();
        _builder.append_statement({.kind = ast::StatementKind::if_,
                                   .operands = {read(mask, flat, slot, shape)},
                                   .body = masked,
                                   .location = _location});
        _builder.push_block(masked);
        writer(_builder.cast(read(offsets, flat, slot, shape), runes::type_of<std::uint32_t>(), _location),
               read(values, flat, slot, shape));
        _builder.pop_block();
        _builder.pop_block();
    }
    _ir.nodes.push_back({Op::store, shape, output.type, {offsets, values, mask}, {}, _location});
    _ir.nodes.back().parameter = parameter;
    _ir.nodes.back().block = _builder.current_block();
}
} // namespace runes::ir::detail
