#pragma once
#include "control_flow.hpp"
#include "program.hpp"
#include <algorithm>

namespace runes::interpreter::detail {

// Owned by one dispatch, never by a shared pipeline or stream.
struct DispatchWorkspace {
    GroupMemory shared;
    std::vector<LaneContext> lanes;
    std::vector<LaneContinuation> continuations;
    const LaneStateLayout &state;

    DispatchWorkspace(const ir::Function &function, const LaneStateLayout &layout, std::size_t active_lanes,
                      bool resumable)
        : state{layout} {
        // Validated node IDs are ordered. Keep direct indexing without allocating
        // slots after the last state-bearing node, or any slots for an absent kind.
        const auto local_count = state.local_nodes.empty() ? 0 : static_cast<std::size_t>(state.local_nodes.back()) + 1;
        const auto effect_count =
            state.effect_nodes.empty() ? 0 : static_cast<std::size_t>(state.effect_nodes.back()) + 1;
        if (resumable) continuations.resize(active_lanes);
        for (const auto &a : function.shared_allocations)
            shared.allocations.emplace_back(a.count, zero(a.element_type));
        lanes.reserve(active_lanes);
        for (std::size_t i = 0; i < active_lanes; ++i) {
            LaneContext lane;
            lane.expression_uses = state.expression_uses;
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
        for (const auto id : state.local_nodes) lane.locals[id].reset();
        for (const auto id : state.effect_nodes) lane.effects[id].reset();
        for (std::size_t i = 0; i < lane.private_memory.size(); ++i)
            std::fill(lane.private_memory[i].begin(), lane.private_memory[i].end(),
                      zero(function.private_allocations[i].element_type));
        lane.loop_iterations = 0;
        // EvaluationCache clears its values on every top-level evaluate, retaining
        // capacity safely. It never reuses values across expression invocations.
    }
};

} // namespace runes::interpreter::detail
