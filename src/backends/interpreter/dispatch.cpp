#include "dispatch.hpp"
#include "workspace.hpp"
#include "control_flow.hpp"
#include <algorithm>

namespace runes::interpreter::detail {

[[nodiscard]] std::expected<void, Error> execute_group(const ExecutionRequest &command, DispatchSize group_id,
                                                       DispatchWorkspace &workspace, bool run_to_completion) {
    const auto &function = command.function;
    const bool reuse = group_id.x != 0 || group_id.y != 0 || group_id.z != 0;
    if (reuse) workspace.reset_group(function);
    auto &shared = workspace.shared;
    std::size_t lane_count = 0;
    const DispatchSize origin{
        group_id.x * command.threadgroup.x,
        group_id.y * command.threadgroup.y,
        group_id.z * command.threadgroup.z,
    };
    const DispatchSize active{
        std::min(command.threadgroup.x, command.dispatch.x - origin.x),
        std::min(command.threadgroup.y, command.dispatch.y - origin.y),
        std::min(command.threadgroup.z, command.dispatch.z - origin.z),
    };
    for (std::uint32_t z = 0; z < active.z; ++z) {
        for (std::uint32_t y = 0; y < active.y; ++y) {
            for (std::uint32_t x = 0; x < active.x; ++x) {
                const DispatchSize global{
                    origin.x + x,
                    origin.y + y,
                    origin.z + z,
                };
                auto &lane = workspace.lanes[run_to_completion ? 0 : lane_count];
                if (reuse || (run_to_completion && lane_count != 0)) workspace.reset_lane(lane, function);
                ++lane_count;
                lane.function = &function;
                lane.bindings = &command.bindings;
                lane.dispatch = command.dispatch;
                lane.group_size = command.threadgroup;
                lane.global_id = global;
                lane.trace = command.trace && global == command.trace->id() ? command.trace : nullptr;
                lane.local_id = {x, y, z};
                lane.group_id = group_id;
                lane.shared = &shared;
                if (run_to_completion) {
                    const auto segment = command.segments.front();
                    auto signal = execute_block(function.entry_block, lane, segment.begin, segment.end);
                    if (!signal) return std::unexpected(signal.error());
                }
            }
        }
    }

    if (run_to_completion) return {};
    const auto lanes = std::span{workspace.lanes}.first(lane_count);
    if (command.resumable) {
        const auto continuations = std::span{workspace.continuations}.first(lane_count);
        // Restart execution while retaining each lane's frame capacity between groups.
        for (auto &continuation : continuations) continuation.frames.assign(1, {.block = function.entry_block});
        while (true) {
            auto rendezvous = resume_lane(lanes.front(), continuations.front());
            if (!rendezvous) return std::unexpected(rendezvous.error());
            for (std::size_t i = 1; i < lane_count; ++i) {
                auto reached = resume_lane(lanes[i], continuations[i]);
                if (!reached) return std::unexpected(reached.error());
#ifndef NDEBUG
                if (*reached != *rendezvous)
                    return std::unexpected(Error{.code = ErrorCode::execution_failed,
                        .message = "workgroup lanes reached different barriers"});
#endif
            }
            if (!*rendezvous) return {};
        }
    }
    for (const auto segment : command.segments) {
        for (auto &lane : lanes) {
            auto signal = execute_block(function.entry_block, lane, segment.begin, segment.end);
            if (!signal) return std::unexpected(signal.error());
        }
    }
    return {};
}

[[nodiscard]] std::expected<void, Error>
execute_dispatch(const ExecutionRequest &command) {
    const DispatchSize maximum_active{std::min(command.dispatch.x, command.threadgroup.x),
                                      std::min(command.dispatch.y, command.threadgroup.y),
                                      std::min(command.dispatch.z, command.threadgroup.z)};
    // Without barriers, lanes already execute to completion in order. Retain one
    // lane's storage while keeping shared memory alive for the entire group.
    const bool run_to_completion = !command.resumable && command.segments.size() == 1;
    const auto active_lanes = run_to_completion ? std::size_t{1} : static_cast<std::size_t>(maximum_active.volume());
    DispatchWorkspace workspace{command.function, command.state, active_lanes, command.resumable};
    const DispatchSize groups{
        1u + (command.dispatch.x - 1u) / command.threadgroup.x,
        1u + (command.dispatch.y - 1u) / command.threadgroup.y,
        1u + (command.dispatch.z - 1u) / command.threadgroup.z,
    };
    for (std::uint32_t z = 0; z < groups.z; ++z) {
        for (std::uint32_t y = 0; y < groups.y; ++y) {
            for (std::uint32_t x = 0; x < groups.x; ++x) {
                if (auto result = execute_group(command, {x, y, z}, workspace, run_to_completion); !result) {
                    return result;
                }
            }
        }
    }
    return {};
}

} // namespace runes::interpreter::detail
