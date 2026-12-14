#include "tile.hpp"
#include "ast/statement_payloads.hpp"
#include <unordered_map>

namespace runes::ir::detail {
namespace {
class TileGraphExpansion {
    ThreadgroupSize block_size;
    std::unordered_map<const ast::Function *, std::shared_ptr<const ast::Function>> memo;

  public:
    explicit TileGraphExpansion(ThreadgroupSize size) : block_size{size} {}

    std::shared_ptr<const ast::Function> run(const std::shared_ptr<const ast::Function> &source) {
        if (auto found = memo.find(source.get()); found != memo.end()) return found->second;
        std::vector<std::shared_ptr<const ast::Function>> callees;
        bool changed = !source->tiles.nodes.empty();
        for (const auto &call : source->calls) {
            callees.push_back(run(call.callee));
            changed |= callees.back() != call.callee;
        }
        if (!changed) return memo.emplace(source.get(), source).first->second;
        auto output = std::make_shared<ast::Function>(*source);
        for (std::size_t i = 0; i < callees.size(); ++i) output->calls[i].callee = std::move(callees[i]);
        if (source->tiles.nodes.empty()) return memo.emplace(source.get(), output).first->second;
        output->nodes.clear();
        output->blocks.clear();
        output->private_allocations.clear();
        output->shared_allocations.clear();
        output->tiles = {};
        output->entry_block = 0;
        ast::FunctionBuilder builder{output};
        std::unordered_map<std::uint32_t, std::unique_ptr<TileExpansion>> layouts;
        std::vector<tile::ValueId> tile_values;
        std::vector<ast::ExprId> nodes;
        std::vector<ast::BlockId> blocks{0};
        std::vector<std::uint32_t> private_ids, shared_ids;
        std::vector<std::uint32_t> positions(source->blocks.size());
        struct StatementPosition {
            ast::BlockId block;
            std::size_t index;
        };
        std::vector<StatementPosition> statements;
        const auto prefix = [&](std::size_t node_count, std::size_t block_count, std::size_t private_count,
                                std::size_t shared_count, const std::vector<std::uint32_t> &ends) {
            while (blocks.size() < block_count) blocks.push_back(builder.create_block());
            while (private_ids.size() < private_count) {
                private_ids.push_back(static_cast<std::uint32_t>(output->private_allocations.size()));
                output->private_allocations.push_back(source->private_allocations[private_ids.size() - 1]);
            }
            while (shared_ids.size() < shared_count) {
                shared_ids.push_back(static_cast<std::uint32_t>(output->shared_allocations.size()));
                output->shared_allocations.push_back(source->shared_allocations[shared_ids.size() - 1]);
            }
            while (nodes.size() < node_count) nodes.push_back(builder.append_node(source->nodes[nodes.size()]));
            for (std::size_t b = 0; b < ends.size(); ++b)
                while (positions[b] < ends[b]) {
                    const auto &statement = source->blocks[b].statements[positions[b]++];
                    if (statement.kind == ast::StatementKind::tile) continue;
                    auto &destination = output->block(blocks[b]).statements;
                    statements.push_back({blocks[b], destination.size()});
                    destination.push_back(statement);
                }
        };
        const auto scalar = [&](ast::ExprId id) { return id == ast::invalid_expr ? id : nodes.at(id); };
        for (const auto &operation : source->tiles.nodes) {
            if (block_size.y != 1 || block_size.z != 1 || block_size.x < operation.group_size ||
                (operation.op == tile::Op::dot && block_size.x != operation.group_size))
                ast::detail::fail("tile layout is incompatible with the kernel block size", operation.location,
                                  ErrorCode::invalid_binding);
            prefix(operation.scalar_count, operation.block_count, operation.private_count, operation.shared_count,
                   operation.statement_counts);
            builder.push_block(blocks.at(operation.block));
            auto &layout = layouts[operation.group_size];
            if (!layout) layout = std::make_unique<TileExpansion>(builder, operation.group_size);
            auto &tiles = *layout;
            tiles.location(operation.location);
            const auto operand = [&](unsigned i) { return tile_values.at(operation.operands.at(i)); };
            tile::ValueId result = ~0u;
            switch (operation.op) {
            case tile::Op::splat:
                result = tiles.splat(scalar(operation.scalar), operation.shape);
                break;
            case tile::Op::arange:
                result = tiles.arange(operation.code, operation.code + operation.shape[0]);
                break;
            case tile::Op::unary:
                result = tiles.unary(static_cast<UnaryOp>(operation.code), operand(0));
                break;
            case tile::Op::binary:
                result = tiles.binary(static_cast<BinaryOp>(operation.code), operand(0), operand(1));
                break;
            case tile::Op::intrinsic:
                result = tiles.intrinsic(static_cast<IntrinsicOp>(operation.code), operand(0));
                break;
            case tile::Op::cast:
                result = tiles.cast(operand(0), operation.element_type);
                break;
            case tile::Op::select:
                result = tiles.select(operand(0), operand(1), operand(2));
                break;
            case tile::Op::reshape:
                result = tiles.reshape(operand(0), operation.shape);
                break;
            case tile::Op::transpose:
                result = tiles.transpose(operand(0));
                break;
            case tile::Op::sum:
            case tile::Op::max:
                result = tiles.reduce(operand(0), operation.code, operation.op == tile::Op::max);
                break;
            case tile::Op::dot:
                result = tiles.dot(operand(0), operand(1));
                break;
            case tile::Op::local:
                result = tiles.local(operand(0));
                break;
            case tile::Op::assign:
                tiles.assign(operand(0), operand(1));
                break;
            case tile::Op::load:
                result = tiles.load(
                    operand(0), operand(1), scalar(operation.scalar), operation.element_type,
                    [&](auto index) {
                        if (operation.base != ast::invalid_expr)
                            index = builder.binary(BinaryOp::add, index, scalar(operation.base),
                                                   type_of<std::uint32_t>(), operation.location);
                        return builder.buffer_read(operation.parameter, index, operation.element_type,
                                                   operation.location);
                    },
                    operation.parameter, operation.fp16_storage);
                break;
            case tile::Op::store:
                tiles.store(
                    operand(0), operand(1), operand(2),
                    [&](auto index, auto value) {
                        if (operation.base != ast::invalid_expr)
                            index = builder.binary(BinaryOp::add, index, scalar(operation.base),
                                                   type_of<std::uint32_t>(), operation.location);
                        builder.buffer_write(operation.parameter, index, value, operation.location);
                    },
                    operation.parameter);
                break;
            }
            if ((operation.result == ~0u) != (result == ~0u) ||
                (operation.result != ~0u && operation.result != tile_values.size()))
                throw ast::BuildFailure{Error{.message = "Tile expansion changed its value numbering"}};
            if (result != ~0u) tile_values.push_back(result);
            builder.pop_block();
        }
        std::vector<std::uint32_t> ends;
        for (const auto &block : source->blocks) ends.push_back(static_cast<std::uint32_t>(block.statements.size()));
        prefix(source->nodes.size(), source->blocks.size(), source->private_allocations.size(),
               source->shared_allocations.size(), ends);
        // Scalar nodes may have forward references. Resolve those only after
        // every original ID has its final position among expanded Tile nodes.
        for (auto id : nodes) {
            auto &node = output->node(id);
            for (auto &operand : node.operands) operand = scalar(operand);
            if (node.kind == ast::ExpressionKind::private_read) node.index = private_ids.at(node.index);
            if (node.kind == ast::ExpressionKind::shared_read) node.index = shared_ids.at(node.index);
        }
        for (const auto &position : statements) {
            auto &statement = output->block(position.block).statements[position.index];
            for (auto &operand : statement.operands) operand = scalar(operand);
            statement.dispatch_selector = scalar(statement.dispatch_selector);
            if (statement.body != ast::invalid_block) statement.body = blocks.at(statement.body);
            if (statement.else_body != ast::invalid_block) statement.else_body = blocks.at(statement.else_body);
            if (statement.kind == ast::StatementKind::private_write) statement.index = private_ids.at(statement.index);
            if (statement.kind == ast::StatementKind::shared_write) statement.index = shared_ids.at(statement.index);
        }
        for (std::size_t i = 0; i < source->tile_dots.size(); ++i) {
            auto &dot = output->tile_dots[i];
            dot.shared_a = shared_ids.at(dot.shared_a);
            dot.shared_b = shared_ids.at(dot.shared_b);
            dot.private_output = private_ids.at(dot.private_output);
        }
        for (auto &formal : output->formals) formal.node = scalar(formal.node);
        for (auto &call : output->calls) {
            for (auto &argument : call.arguments) argument.node = scalar(argument.node);
            for (auto &result : call.results) result = scalar(result);
        }
        for (auto &returned : output->returns)
            for (auto &value : returned.values) value = scalar(value);
        output->entry_block = blocks.at(source->entry_block);
        return memo.emplace(source.get(), output).first->second;
    }
};
} // namespace
std::shared_ptr<const ast::Function> expand_tiles(const std::shared_ptr<const ast::Function> &function) {
    return TileGraphExpansion{function->effective_block_size()}.run(function);
}
} // namespace runes::ir::detail
