#pragma once

#include <runes/ir.hpp>

namespace runes::ir {

// Subgroup reductions are convergence-sensitive effects, not math intrinsics.
// Their anchored expression statement executes once and defines a snapshot.
[[nodiscard]] constexpr bool is_subgroup_node(NodeKind kind) noexcept {
    return kind == NodeKind::subgroup_size || kind == NodeKind::subgroup_lane_id ||
           kind == NodeKind::subgroup_sum;
}
[[nodiscard]] constexpr bool is_collective(NodeKind kind) noexcept { return kind == NodeKind::subgroup_sum; }
[[nodiscard]] inline bool has_subgroup_nodes(const Function &function) noexcept {
    for (const auto &node : function.nodes)
        if (is_subgroup_node(node.kind))
            return true;
    return false;
}
[[nodiscard]] inline bool has_collectives(const Function &function) noexcept {
    for (const auto &node : function.nodes)
        if (is_collective(node.kind))
            return true;
    return false;
}

} // namespace runes::ir
