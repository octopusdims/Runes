#pragma once

#include <runes/runtime/rhi/pipeline.hpp>
#include <runes/debug/trace.hpp>
#include "program.hpp"

namespace runes::interpreter::detail {

class InterpreterPipeline final : public rhi::PipelineImpl {
  public:
    using rhi::PipelineImpl::PipelineImpl;

    LaneStateLayout lane_state;
    std::shared_ptr<DebugTrace> trace;
    std::vector<StatementRange> segments;
    bool resumable{false};
};

} // namespace runes::interpreter::detail
