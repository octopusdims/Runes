#pragma once
#include <runes/core/program.hpp>
#include <runes/error.hpp>
#include "reachable_blocks.hpp"
#include <algorithm>
#include <functional>
#include <memory>
#include <stdexcept>
#include <vector>

namespace runes::ir::detail {
struct Leaf {
    Type type;
    std::uint32_t offset;
    std::uint32_t component;
};

inline std::vector<Leaf> leaves(Type type) {
    std::vector<Leaf> result;
    std::uint32_t component = 0;
    const auto visit = [&](auto &&self, Type value, std::size_t offset) -> void {
        if (value.is_aggregate()) {
            for (std::size_t i = 0; i < value.aggregate->member_count(); ++i)
                self(self, type_from_layout(value.aggregate->member_type(i)),
                     offset + value.aggregate->member_offset(i));
        } else {
            result.push_back({value, static_cast<std::uint32_t>(offset), component});
            component += static_cast<std::uint32_t>(value.scalar_count());
        }
    };
    visit(visit, type, 0);
    return result;
}

template <typename Function, typename Node, typename Statement> class AggregateLowering {
    using NodeId = std::uint32_t;
    using BlockId = std::uint32_t;
    using NodeKind = decltype(Node::kind);
    using StatementKind = decltype(Statement::kind);
    static constexpr NodeId invalid_node = ~NodeId{0};
    const Function &source;
    std::shared_ptr<Function> output;
    std::vector<std::vector<NodeId>> nodes;
    std::vector<bool> mapped;
    std::vector<std::vector<std::uint32_t>> allocations;
    std::vector<std::vector<std::size_t>> anchors;
    std::vector<bool> reachable;

    NodeId append(Node n) {
        n.id = static_cast<NodeId>(output->nodes.size());
        output->nodes.push_back(std::move(n));
        return output->nodes.back().id;
    }

    NodeId zero(Type type, const SourceLocation &location) {
        Node n{.kind = NodeKind::constant, .type = type, .location = location};
        if (type.is_matrix()) {
            const auto column = zero(Type{type.scalar, type.lanes}, location);
            n.kind = NodeKind::construct;
            n.immediate[0] = type.columns;
            std::fill_n(n.operands.begin(), type.columns, column);
        }
        return append(std::move(n));
    }

    std::pair<std::size_t, std::size_t> member_range(Type type, std::size_t index) {
        std::size_t begin = 0;
        for (std::size_t i = 0; i < index; ++i)
            begin += leaves(type_from_layout(type.aggregate->member_type(i))).size();
        return {begin, leaves(type_from_layout(type.aggregate->member_type(index))).size()};
    }

    NodeId scalar_node(NodeId id) {
        if (id == invalid_node) return id;
        const auto &values = map_node(id);
        if (values.size() != 1) throw std::logic_error{"aggregate used by a primitive IR operation"};
        return values.front();
    }

    void emit(std::vector<Statement> &out, Statement s) { out.push_back(std::move(s)); }

    void snapshot(std::vector<Statement> &out, std::vector<NodeId> &values, const SourceLocation &location) {
        if (values.size() < 2) return;
        for (auto &value : values) {
            const auto saved =
                append(Node{.kind = NodeKind::local, .type = output->node(value).type, .location = location});
            emit(out, Statement{.kind = StatementKind::declare_local,
                                .operands = {saved, value, invalid_node, invalid_node},
                                .location = location});
            value = saved;
        }
    }

    std::uint32_t private_leaf(std::uint32_t allocation, Type type, std::uint32_t offset) const {
        const auto fields = leaves(source.private_allocations.at(allocation).element_type);
        for (std::size_t i = 0; i < fields.size(); ++i)
            if (fields[i].type == type && fields[i].offset == offset) return allocations.at(allocation).at(i);
        throw std::logic_error{"private access does not identify a declared field"};
    }

    void statement(std::vector<Statement> &out, Statement s) {
        if constexpr (requires { s.dispatch_selector; })
            if (s.dispatch_selector != invalid_node) s.dispatch_selector = scalar_node(s.dispatch_selector);
        if (s.kind == StatementKind::expression && s.operands[0] != invalid_node &&
            source.node(s.operands[0]).type.is_aggregate()) {
            for (const auto value : map_node(s.operands[0])) {
                auto leaf = s;
                leaf.operands[0] = value;
                emit(out, std::move(leaf));
            }
            return;
        }
        if (s.kind == StatementKind::declare_local || s.kind == StatementKind::assign_local) {
            const auto targets = map_node(s.operands[0]);
            auto values = s.operands[1] == invalid_node ? std::vector<NodeId>(targets.size(), invalid_node)
                                                        : map_node(s.operands[1]);
            if (targets.size() != values.size()) throw std::logic_error{"aggregate assignment shape mismatch"};
            if (s.kind == StatementKind::assign_local) {
                // Read every source leaf before touching any destination. This
                // also handles overlapping references and nested self-copies.
                snapshot(out, values, s.location);
            }
            for (std::size_t i = 0; i < targets.size(); ++i) {
                auto leaf = s;
                leaf.operands[0] = targets[i];
                leaf.operands[1] = values[i];
                emit(out, std::move(leaf));
            }
            return;
        }
        if ((s.kind == StatementKind::buffer_write || s.kind == StatementKind::private_write) &&
            source.node(s.operands[1]).type.is_aggregate()) {
            const auto fields = leaves(source.node(s.operands[1]).type);
            auto values = map_node(s.operands[1]);
            const auto index = scalar_node(s.operands[0]);
            snapshot(out, values, s.location);
            for (std::size_t i = 0; i < values.size(); ++i) {
                auto leaf = s;
                leaf.operands = {index, values[i], invalid_node, invalid_node};
                if (s.kind == StatementKind::private_write) {
                    leaf.index = private_leaf(s.index, fields[i].type, s.byte_offset + fields[i].offset);
                    leaf.byte_offset = 0;
                } else
                    leaf.byte_offset += fields[i].offset;
                emit(out, std::move(leaf));
            }
            return;
        }
        for (auto &operand : s.operands) operand = scalar_node(operand);
        if (s.kind == StatementKind::private_write) {
            s.index = private_leaf(s.index, output->node(s.operands[1]).type, s.byte_offset);
            s.byte_offset = 0;
        }
        emit(out, std::move(s));
    }

  public:
    explicit AggregateLowering(const Function &f, bool discard_unreachable = false)
        : source{f}, output{std::make_shared<Function>(f)}, nodes(f.nodes.size()), mapped(f.nodes.size()),
          allocations(f.private_allocations.size()), anchors(f.blocks.size()),
          reachable(discard_unreachable ? structurally_reachable_blocks(f) : std::vector<bool>{}) {
        output->nodes.clear();
        output->private_allocations.clear();
        for (std::size_t i = 0; i < f.private_allocations.size(); ++i) {
            const auto &allocation = f.private_allocations[i];
            for (const auto &leaf : leaves(allocation.element_type)) {
                allocations[i].push_back(static_cast<std::uint32_t>(output->private_allocations.size()));
                output->private_allocations.push_back({leaf.type, allocation.count, allocation.name});
            }
        }
        for (auto &dot : output->tile_dots) dot.private_output = allocations.at(dot.private_output).front();
    }

    const std::vector<NodeId> &map_node(NodeId id) {
        if (mapped.at(id)) return nodes[id];
        mapped[id] = true;
        const auto &n = source.node(id);
        auto &result = nodes[id];
        if (n.kind == NodeKind::aggregate_extract) {
            const auto &whole = map_node(n.operands[0]);
            const auto [begin, count] = member_range(source.node(n.operands[0]).type, n.index);
            result.assign(whole.begin() + begin, whole.begin() + begin + count);
        } else if (n.kind == NodeKind::aggregate_insert) {
            result = map_node(n.operands[0]);
            const auto &field = map_node(n.operands[1]);
            const auto [begin, count] = member_range(n.type, n.index);
            if (count != field.size()) throw std::logic_error{"aggregate insertion shape mismatch"};
            std::copy(field.begin(), field.end(), result.begin() + begin);
        } else if (n.type.is_aggregate()) {
            const auto fields = leaves(n.type);
            for (std::size_t i = 0; i < fields.size(); ++i) {
                if (n.kind == NodeKind::constant) {
                    result.push_back(zero(fields[i].type, n.location));
                    continue;
                }
                if (n.kind != NodeKind::local && n.kind != NodeKind::buffer_read && n.kind != NodeKind::uniform_read &&
                    n.kind != NodeKind::private_read)
                    throw std::logic_error{"unsupported aggregate IR operation"};
                auto leaf = n;
                leaf.type = fields[i].type;
                for (auto &operand : leaf.operands) operand = scalar_node(operand);
                if (n.kind == NodeKind::private_read) {
                    leaf.index = private_leaf(n.index, leaf.type, n.immediate[0] + fields[i].offset);
                    leaf.immediate = {};
                }
                if (n.kind == NodeKind::buffer_read || n.kind == NodeKind::uniform_read) {
                    leaf.immediate[0] += fields[i].offset;
                    leaf.immediate[1] += fields[i].component;
                    leaf.immediate[2] = 1; // canonical record field access
                }
                result.push_back(append(std::move(leaf)));
            }
        } else {
            auto primitive = n;
            for (auto &operand : primitive.operands) operand = scalar_node(operand);
            if (n.kind == NodeKind::private_read) {
                primitive.index = private_leaf(n.index, n.type, n.immediate[0]);
                primitive.immediate = {};
            }
            result.push_back(append(std::move(primitive)));
        }
        return result;
    }

    std::shared_ptr<Function> run() {
        for (const auto &n : source.nodes) (void)map_node(n.id);
        for (std::size_t i = 0; i < source.blocks.size(); ++i) {
            auto &block = output->blocks[i];
            block.statements.clear();
            if (!reachable.empty() && !reachable[i]) continue;
            for (const auto &s : source.blocks[i].statements) {
                anchors[i].push_back(block.statements.size());
                statement(block.statements, s);
            }
        }
        return output;
    }

    std::size_t anchor(BlockId block, std::size_t index) const { return anchors.at(block).at(index); }
};

} // namespace runes::ir::detail
