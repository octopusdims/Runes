#include <runes/ast/function_builder.hpp>
#include "core/program_validation.hpp"
#include <algorithm>
#include <limits>

namespace runes::tile {
namespace {
[[noreturn]] void fail(const Node &node, std::string message) {
    throw ast::BuildFailure{
        Error{.code = ErrorCode::invalid_program, .message = std::move(message), .location = node.location}};
}
std::uint32_t count(const Node &node, const Shape &shape) {
    if (shape.size() > 2) fail(node, "tiles support at most two dimensions");
    std::uint32_t size = 1;
    for (auto extent : shape) {
        if (!extent || extent > 65536 || size > 65536 / extent)
            fail(node, "tile extents must be positive and fit the 65536-element limit");
        size *= extent;
    }
    return size;
}
Shape broadcast(const Node &node, Shape a, Shape b) {
    const auto rank = std::max(a.size(), b.size());
    a.insert(a.begin(), rank - a.size(), 1);
    b.insert(b.begin(), rank - b.size(), 1);
    for (std::size_t i = 0; i < rank; ++i) {
        if (a[i] != b[i] && a[i] != 1 && b[i] != 1) fail(node, "tile shapes do not broadcast");
        a[i] = std::max(a[i], b[i]);
    }
    return a;
}
Type arithmetic(Type a, Type b) {
    return a.scalar == ScalarKind::f32 || b.scalar == ScalarKind::f32   ? type_of<float>()
           : a.scalar == ScalarKind::i32 || b.scalar == ScalarKind::i32 ? type_of<std::int32_t>()
                                                                        : a;
}
Node infer(const ast::Function &scalar, const Function &graph, Node node) {
    if (!node.group_size) node.group_size = graph.group_size;
    if (!node.group_size) fail(node, "tile workgroup size must be positive");
    if ((node.op == Op::unary || node.op == Op::binary || node.op == Op::intrinsic) && node.code > 255u)
        fail(node, "invalid tile arithmetic opcode");
    const auto arity = node.op == Op::splat || node.op == Op::arange ? 0u
                       : node.op == Op::binary || node.op == Op::load || node.op == Op::dot || node.op == Op::assign
                           ? 2u
                       : node.op == Op::store || node.op == Op::select ? 3u
                                                                       : 1u;
    if (node.operands.size() != arity) fail(node, "tile operation has the wrong operand count");
    for (auto id : node.operands) {
        if (id >= graph.values.size()) fail(node, "tile operation uses an unavailable value");
        if (graph.value(id).group_size != node.group_size) fail(node, "tile operands use different blocked layouts");
    }
    const auto &input = [&](unsigned i) -> const Node & { return graph.value(node.operands.at(i)); };
    const auto scalar_type = [&](ast::ExprId id) {
        if (id >= scalar.nodes.size()) fail(node, "tile operation has an invalid scalar input");
        return scalar.node(id).type;
    };
    if (node.base != ast::invalid_expr &&
        ((node.op != Op::load && node.op != Op::store) || scalar_type(node.base) != type_of<std::uint32_t>()))
        fail(node, "tile buffer base must be a scalar u32");
    if (node.scalar != ast::invalid_expr && node.op != Op::splat && node.op != Op::load)
        fail(node, "tile operation has an unexpected scalar input");
    node.collective = false;
    switch (node.op) {
    case Op::splat:
        node.element_type = scalar_type(node.scalar);
        break;
    case Op::arange:
        if (node.shape.size() != 1 || node.code > std::numeric_limits<std::uint32_t>::max() - node.shape[0])
            fail(node, "arange requires a nonempty static range");
        node.element_type = type_of<std::uint32_t>();
        break;
    case Op::reshape:
        if (count(node, node.shape) != count(node, input(0).shape)) fail(node, "tile reshape changes element count");
        node.element_type = input(0).element_type;
        break;
    case Op::unary:
    case Op::intrinsic:
    case Op::local:
    case Op::cast:
        node.shape = input(0).shape;
        if (node.op != Op::cast) node.element_type = input(0).element_type;
        break;
    case Op::binary: {
        const auto op = static_cast<BinaryOp>(node.code);
        node.shape = broadcast(node, input(0).shape, input(1).shape);
        const auto comparison = op >= BinaryOp::equal && op <= BinaryOp::greater_equal;
        node.element_type = comparison || op == BinaryOp::logical_and || op == BinaryOp::logical_or
                                ? type_of<bool>()
                                : arithmetic(input(0).element_type, input(1).element_type);
        break;
    }
    case Op::select:
        if (input(0).element_type != type_of<bool>()) fail(node, "tile select condition must be boolean");
        node.shape = broadcast(node, broadcast(node, input(1).shape, input(2).shape), input(0).shape);
        node.element_type = arithmetic(input(1).element_type, input(2).element_type);
        break;
    case Op::transpose:
        if (input(0).shape.size() != 2) fail(node, "tile transpose requires two dimensions");
        node.shape = {input(0).shape[1], input(0).shape[0]};
        node.element_type = input(0).element_type;
        node.collective = true;
        break;
    case Op::sum:
    case Op::max:
        if (node.code >= input(0).shape.size()) fail(node, "tile reduction axis out of range");
        node.shape = input(0).shape;
        node.shape.erase(node.shape.begin() + node.code);
        node.element_type = input(0).element_type;
        if (node.element_type == type_of<bool>()) fail(node, "tile reduction requires numeric elements");
        node.collective = true;
        break;
    case Op::dot:
        if (input(0).shape.size() != 2 || input(1).shape.size() != 2 || input(0).shape[1] != input(1).shape[0] ||
            input(0).element_type != type_of<float>() || input(1).element_type != type_of<float>())
            fail(node, "tile dot requires compatible rank-two FP32 compute tiles");
        node.shape = {input(0).shape[0], input(1).shape[1]};
        node.element_type = type_of<float>();
        node.collective = true;
        break;
    case Op::assign:
        if (input(0).shape != input(1).shape || input(0).element_type != input(1).element_type)
            fail(node, "tile assignment changes type or shape");
        node.shape = input(0).shape;
        node.element_type = input(0).element_type;
        break;
    case Op::load:
    case Op::store: {
        if (node.parameter >= scalar.parameters.size()) fail(node, "tile buffer parameter is out of range");
        const auto &parameter = scalar.parameters[node.parameter];
        const bool load = node.op == Op::load;
        if (parameter.kind != ParameterKind::buffer ||
            (load ? parameter.access == ResourceAccess::write : parameter.access == ResourceAccess::read))
            fail(node, "tile operation violates its buffer access contract");
        node.element_type = parameter.element_type;
        if (!input(0).element_type.is_integer() || input(load ? 1 : 2).element_type != type_of<bool>())
            fail(node, "tile buffer offsets must be integers and its mask must be boolean");
        if (load ? scalar_type(node.scalar) != node.element_type : input(1).element_type != node.element_type)
            fail(node, "tile buffer value type does not match its element type");
        node.shape = broadcast(node, input(0).shape, input(1).shape);
        if (!load) node.shape = broadcast(node, node.shape, input(2).shape);
        if (node.fp16_storage && (!load || node.element_type != type_of<float>()))
            fail(node, "FP16 provenance requires a floating Tile load");
        break;
    }
    default:
        fail(node, "unknown tile operation");
    }
    count(node, node.shape);
    if (node.element_type.is_aggregate() || node.element_type.columns != 1 || node.element_type.lanes != 1)
        fail(node, "tile elements must be scalar values");
    if (node.op == Op::binary || node.op == Op::select || node.op == Op::load || node.op == Op::store)
        for (auto id : node.operands) node.collective |= graph.value(id).shape != node.shape;
    if (node.op == Op::unary || node.op == Op::binary || node.op == Op::intrinsic || node.op == Op::cast) {
        ast::Function types;
        auto operand_type = input(0).element_type;
        if (node.op == Op::binary) operand_type = arithmetic(operand_type, input(1).element_type);
        types.nodes = {{.id = 0, .type = operand_type}, {.id = 1, .type = operand_type}};
        ast::Expression expression{.id = 2,
                                   .type = node.element_type,
                                   .operands = {0, ast::invalid_expr, ast::invalid_expr, ast::invalid_expr}};
        if (node.op == Op::binary) {
            expression.kind = ast::ExpressionKind::binary;
            expression.operands[1] = 1;
            expression.binary = static_cast<BinaryOp>(node.code);
        } else if (node.op == Op::unary) {
            expression.kind = ast::ExpressionKind::unary;
            expression.unary = static_cast<UnaryOp>(node.code);
        } else if (node.op == Op::cast)
            expression.kind = ast::ExpressionKind::cast;
        else {
            expression.kind = ast::ExpressionKind::intrinsic;
            expression.intrinsic = static_cast<IntrinsicOp>(node.code);
            if (intrinsic_arity(expression.intrinsic) != 1) fail(node, "tile intrinsic must have one operand");
        }
        types.nodes.push_back(expression);
        if (auto valid =
                runes::detail::ProgramRules<ast::Function, ast::Expression, ast::Statement>::validate_node_types(
                    types, expression);
            !valid) {
            auto error = valid.error();
            error.location = node.location;
            throw ast::BuildFailure{std::move(error)};
        }
    }
    node.result = node.op == Op::store || node.op == Op::assign ? ~0u : static_cast<ValueId>(graph.values.size());
    node.detail = std::to_string(node.code);
    return node;
}
} // namespace

ValueId append(ast::FunctionBuilder &builder, Node node) {
    auto &function = builder.function();
    auto &graph = function.tiles;
    node = infer(function, graph, std::move(node));
    node.block = builder.current_block();
    node.scalar_count = static_cast<std::uint32_t>(function.nodes.size());
    node.block_count = static_cast<std::uint32_t>(function.blocks.size());
    node.private_count = static_cast<std::uint32_t>(function.private_allocations.size());
    node.shared_count = static_cast<std::uint32_t>(function.shared_allocations.size());
    node.statement_counts.clear();
    node.statement_counts.reserve(function.blocks.size());
    for (const auto &block : function.blocks)
        node.statement_counts.push_back(static_cast<std::uint32_t>(block.statements.size()));
    const auto index = static_cast<std::uint32_t>(graph.nodes.size());
    const auto result = node.result;
    builder.append_statement({.kind = ast::StatementKind::tile, .index = index, .location = node.location});
    graph.nodes.push_back(std::move(node));
    if (result != ~0u) graph.values.push_back(index);
    return result;
}

std::expected<void, Error> validate(const ast::Function &function) try {
    const auto &graph = function.tiles;
    if (graph.nodes.empty()) {
        if (!graph.values.empty()) return std::unexpected(Error{.message = "tile value index is invalid"});
        return {};
    }
    Function prefix;
    prefix.group_size = graph.group_size;
    std::vector<std::uint32_t> statement_counts(function.blocks.size());
    std::uint32_t nodes = 0, blocks = 0, private_count = 0, shared_count = 0;
    std::vector<unsigned> uses(graph.nodes.size());
    for (const auto &block : function.blocks)
        for (const auto &statement : block.statements)
            if (statement.kind == ast::StatementKind::tile) {
                if (statement.index >= uses.size() || ++uses[statement.index] != 1)
                    return std::unexpected(Error{.message = "tile statement has an invalid or repeated operation"});
                if (statement.body != ast::invalid_block || statement.else_body != ast::invalid_block ||
                    std::any_of(statement.operands.begin(), statement.operands.end(),
                                [](auto id) { return id != ast::invalid_expr; }))
                    return std::unexpected(Error{.message = "tile statement has unexpected scalar operands or blocks"});
            }
    for (std::size_t i = 0; i < graph.nodes.size(); ++i) {
        const auto &node = graph.nodes[i];
        if (uses[i] != 1) fail(node, "tile operation has no statement");
        const auto inferred = infer(function, prefix, node);
        if (node.shape != inferred.shape || node.element_type != inferred.element_type ||
            node.result != inferred.result || node.collective != inferred.collective ||
            node.group_size != inferred.group_size)
            fail(node, "tile operation metadata does not match its operands");
        if (node.scalar_count < nodes || node.scalar_count > function.nodes.size() || node.block_count < blocks ||
            node.block_count > function.blocks.size() || node.private_count < private_count ||
            node.private_count > function.private_allocations.size() || node.shared_count < shared_count ||
            node.shared_count > function.shared_allocations.size() || node.block >= node.block_count ||
            node.statement_counts.size() != node.block_count)
            fail(node, "tile construction checkpoint is invalid");
        for (std::size_t b = 0; b < node.block_count; ++b) {
            const auto end = node.statement_counts[b];
            const auto &statements = function.blocks[b].statements;
            if (end < statement_counts[b] || end > statements.size())
                fail(node, "tile statement checkpoint is invalid");
            for (auto s = statement_counts[b]; s < end; ++s)
                if (statements[s].kind == ast::StatementKind::tile && statements[s].index >= i)
                    fail(node, "tile checkpoint crosses a later operation");
            statement_counts[b] = end;
        }
        const auto position = node.statement_counts[node.block];
        const auto &statements = function.blocks[node.block].statements;
        if (position >= statements.size() || statements[position].kind != ast::StatementKind::tile ||
            statements[position].index != i)
            fail(node, "tile checkpoint does not identify its statement");
        if ((node.scalar != ast::invalid_expr && node.scalar >= node.scalar_count) ||
            (node.base != ast::invalid_expr && node.base >= node.scalar_count))
            fail(node, "tile operation uses a scalar recorded after its checkpoint");
        nodes = node.scalar_count;
        blocks = node.block_count;
        private_count = node.private_count;
        shared_count = node.shared_count;
        prefix.nodes.push_back(node);
        if (node.result != ~0u) prefix.values.push_back(static_cast<std::uint32_t>(i));
    }
    if (prefix.values != graph.values) return std::unexpected(Error{.message = "tile value index is invalid"});
    return {};
} catch (const ast::BuildFailure &failure) {
    return std::unexpected(failure.error());
} catch (const std::exception &failure) {
    return std::unexpected(Error{.message = failure.what()});
}
} // namespace runes::tile
