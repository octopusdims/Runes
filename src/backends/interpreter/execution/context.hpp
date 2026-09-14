#pragma once

#include "value.hpp"
#include "../../../ir/evaluation_cache.hpp"
#include "bindings.hpp"
#include <runes/runtime/rhi/pipeline.hpp>
#include <optional>

namespace runes::interpreter::internal {

struct GroupMemory {
    std::vector<std::vector<Value>> allocations;
};

struct LaneContext {
    const ir::Function *function{nullptr};
    const std::vector<BindingView> *bindings{nullptr};
    DispatchSize dispatch{};
    ThreadgroupSize group_size{};
    DispatchSize global_id{};
    DispatchSize local_id{};
    DispatchSize group_id{};
    GroupMemory *shared{nullptr};
    std::vector<std::vector<Value>> private_memory;
    std::vector<std::optional<Value>> locals;
    std::vector<std::optional<Value>> effects;
    ir::detail::EvaluationCache<std::expected<Value, Error>> expressions;
    std::uint64_t loop_iterations{0};
};

[[nodiscard]] inline std::uint32_t component(const DispatchSize &size, std::uint32_t index) {
    if (index == 0u) { return size.x; }
    if (index == 1u) { return size.y; }
    return size.z;
}

} // namespace runes::interpreter::internal
