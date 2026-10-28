#pragma once
#include "control_flow.hpp"
#include <algorithm>

namespace runes::interpreter::internal {

// Owned by one dispatch, never by a shared pipeline or stream.
struct DispatchWorkspace {
    GroupMemory shared;
    std::vector<LaneContext> lanes;
    std::vector<LaneContinuation> continuations;
    std::vector<ir::NodeId> local_nodes;
    std::vector<ir::NodeId> effect_nodes;

    DispatchWorkspace(const ir::Function &function, std::size_t active_lanes, bool resumable) {
        // Only locals and atomics retain node state between expression evaluations.
        for (const auto &node : function.nodes) {
            if (node.kind == ir::NodeKind::local) local_nodes.push_back(node.id);
            if (node.kind == ir::NodeKind::atomic_fetch_add) effect_nodes.push_back(node.id);
        }
        // Validated node IDs are ordered. Keep direct indexing without allocating
        // slots after the last state-bearing node, or any slots for an absent kind.
        const auto local_count = local_nodes.empty() ? 0 : static_cast<std::size_t>(local_nodes.back()) + 1;
        const auto effect_count = effect_nodes.empty() ? 0 : static_cast<std::size_t>(effect_nodes.back()) + 1;
        if (resumable) continuations.resize(active_lanes);
        for (const auto &a : function.shared_allocations)
            shared.allocations.emplace_back(a.count, zero(a.element_type));
        lanes.reserve(active_lanes);
        for (std::size_t i = 0; i < active_lanes; ++i) {
            LaneContext lane;
            lane.locals.resize(local_count);
            lane.effects.resize(effect_count);
            for (const auto &a : function.private_allocations)
                lane.private_memory.emplace_back(a.count, zero(a.element_type));
            lanes.push_back(std::move(lane));
        }
    }
    void reset_group(const ir::Function &function) {
        for (std::size_t i = 0; i < shared.allocations.size(); ++i)
            std::fill(shared.allocations[i].begin(), shared.allocations[i].end(),
                      zero(function.shared_allocations[i].element_type));
    }
    void reset_lane(LaneContext &lane, const ir::Function &function) {
        for (const auto id : local_nodes) lane.locals[id].reset();
        for (const auto id : effect_nodes) lane.effects[id].reset();
        for (std::size_t i = 0; i < lane.private_memory.size(); ++i)
            std::fill(lane.private_memory[i].begin(), lane.private_memory[i].end(),
                      zero(function.private_allocations[i].element_type));
        lane.loop_iterations = 0;
        // EvaluationCache clears its values on every top-level evaluate, retaining
        // capacity safely. It never reuses values across expression invocations.
    }
};

} // namespace runes::interpreter::internal
