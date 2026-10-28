#pragma once
#include "control_flow.hpp"
#include <algorithm>

namespace runes::interpreter::internal {

// Owned by one dispatch, never by a shared pipeline or stream.
struct DispatchWorkspace {
    GroupMemory shared;
    std::vector<LaneContext> lanes;
    std::vector<LaneContinuation> continuations;

    DispatchWorkspace(const ir::Function &function, std::size_t active_lanes, bool resumable) {
        if (resumable) continuations.resize(active_lanes);
        for (const auto &a : function.shared_allocations)
            shared.allocations.emplace_back(a.count, zero(a.element_type));
        lanes.reserve(active_lanes);
        for (std::size_t i = 0; i < active_lanes; ++i) {
            LaneContext lane;
            lane.locals.resize(function.nodes.size());
            lane.effects.resize(function.nodes.size());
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
        std::fill(lane.locals.begin(), lane.locals.end(), std::nullopt);
        std::fill(lane.effects.begin(), lane.effects.end(), std::nullopt);
        for (std::size_t i = 0; i < lane.private_memory.size(); ++i)
            std::fill(lane.private_memory[i].begin(), lane.private_memory[i].end(),
                      zero(function.private_allocations[i].element_type));
        lane.loop_iterations = 0;
        // EvaluationCache clears its values on every top-level evaluate, retaining
        // capacity safely. It never reuses values across expression invocations.
    }
};

} // namespace runes::interpreter::internal
