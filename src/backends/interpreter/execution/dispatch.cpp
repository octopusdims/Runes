#include "dispatch.hpp"
#include "control_flow.hpp"
#include <algorithm>

namespace runes::interpreter::internal {

[[nodiscard]] std::expected<void, Error>
execute_group(const detail::DispatchCommand &command, DispatchSize group_id) {
    const auto &function = *command.pipeline->function;
    GroupMemory shared;
    for (const auto &allocation : function.shared_allocations) {
        shared.allocations.emplace_back(allocation.count, zero(allocation.element_type));
    }

    std::vector<LaneContext> lanes;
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
                std::vector<std::vector<Value>> private_memory;
                for (const auto &allocation : function.private_allocations) {
                    private_memory.emplace_back(
                        allocation.count, zero(allocation.element_type));
                }
                lanes.emplace_back(LaneContext{
                    .function = &function,
                    .bindings = &command.bindings,
                    .dispatch = command.dispatch,
                    .group_size = command.threadgroup,
                    .global_id = global,
                    .local_id = {x, y, z},
                    .group_id = group_id,
                    .shared = &shared,
                    .private_memory = std::move(private_memory),
                    .locals = std::vector<std::optional<Value>>(function.nodes.size()),
                    .effects = std::vector<std::optional<Value>>(function.nodes.size()),
                });
            }
        }
    }

    const auto &top = function.block(function.entry_block).statements;
    std::size_t segment_begin = 0u;
    for (std::size_t i = 0; i <= top.size(); ++i) {
        const bool barrier = i < top.size() && top[i].kind == ir::StatementKind::barrier;
        if (i != top.size() && !barrier) { continue; }
        for (auto &lane : lanes) {
            auto signal = execute_block(function.entry_block, lane, segment_begin, i);
            if (!signal) { return std::unexpected(signal.error()); }
        }
        segment_begin = i + 1u;
    }
    return {};
}

[[nodiscard]] std::expected<void, Error>
execute_dispatch(const detail::DispatchCommand &command) {
    if (command.pipeline->backend != detail::BackendKind::interpreter) {
        return std::unexpected(Error{.code = ErrorCode::invalid_binding,
                                     .message = "pipeline belongs to a different backend"});
    }
    const DispatchSize groups{
        1u + (command.dispatch.x - 1u) / command.threadgroup.x,
        1u + (command.dispatch.y - 1u) / command.threadgroup.y,
        1u + (command.dispatch.z - 1u) / command.threadgroup.z,
    };
    for (std::uint32_t z = 0; z < groups.z; ++z) {
        for (std::uint32_t y = 0; y < groups.y; ++y) {
            for (std::uint32_t x = 0; x < groups.x; ++x) {
                if (auto result = execute_group(command, {x, y, z}); !result) { return result; }
            }
        }
    }
    return {};
}

} // namespace runes::interpreter::internal
