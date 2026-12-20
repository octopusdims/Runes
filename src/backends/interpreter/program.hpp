#pragma once
#include <runes/ir.hpp>
#include <vector>

namespace runes::interpreter::detail {
// Immutable classification shared by dispatches of a compiled function.
struct LaneStateLayout {
    std::vector<ir::NodeId> local_nodes;
    std::vector<ir::NodeId> effect_nodes;
    std::vector<std::uint8_t> expression_uses;

    LaneStateLayout() = default;
    explicit LaneStateLayout(const ir::Function &function) : expression_uses(function.nodes.size()) {
        for (const auto &node : function.nodes) {
            // Statement operands start separate evaluations. Only edges within
            // an expression can cause a repeated read of the same DAG node.
            for (const auto id : node.operands)
                if (id != ir::invalid_node && expression_uses.at(id) < 2) ++expression_uses[id];
            if (node.kind == ir::NodeKind::local) local_nodes.push_back(node.id);
            if (node.kind == ir::NodeKind::atomic_fetch_add) effect_nodes.push_back(node.id);
        }
    }
};

struct StatementRange { std::size_t begin, end; };
[[nodiscard]] inline std::vector<StatementRange> execution_segments(const ir::Function &function) {
    const auto &top = function.block(function.entry_block).statements;
    std::vector<StatementRange> result;
    std::size_t begin = 0;
    for (std::size_t i = 0; i <= top.size(); ++i) {
        if (i == top.size() || top[i].kind == ir::StatementKind::barrier) {
            result.push_back({begin, i});
            begin = i + 1;
        }
    }
    return result;
}
} // namespace runes::interpreter::detail
