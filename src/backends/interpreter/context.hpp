#pragma once
#include <span>

#include "value.hpp"
#include "ir/evaluation_cache.hpp"
#include "bindings.hpp"
#include <runes/debug/trace.hpp>
#include <runes/runtime/rhi/pipeline.hpp>
#include <optional>

namespace runes::interpreter::detail {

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
    std::span<const std::uint8_t> expression_uses;
    std::uint64_t loop_iterations{0};
    DebugTrace *trace{};
};

[[nodiscard]] inline std::uint32_t component(const DispatchSize &size, std::uint32_t index) {
    if (index == 0u) { return size.x; }
    if (index == 1u) { return size.y; }
    return size.z;
}

} // namespace runes::interpreter::detail
