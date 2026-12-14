#pragma once

#include "bindings.hpp"
#include <runes/debug/trace.hpp>
#include "program.hpp"
#include <runes/runtime/rhi/pipeline.hpp>

namespace runes::interpreter::detail {

struct ExecutionRequest {
    const ir::Function &function;
    const LaneStateLayout &state;
    std::span<const StatementRange> segments;
    const std::vector<BindingView> &bindings;
    DispatchSize dispatch;
    ThreadgroupSize threadgroup;
    bool resumable{false};
    DebugTrace *trace{};
};
[[nodiscard]] std::expected<void, Error> execute_dispatch(const ExecutionRequest &command);

} // namespace runes::interpreter::detail
