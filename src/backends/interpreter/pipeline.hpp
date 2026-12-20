#pragma once

#include <runes/runtime/rhi/pipeline.hpp>
#include <runes/debug/trace.hpp>
#include "program.hpp"

namespace runes::interpreter::detail {

struct InterpreterProgram {
    LaneStateLayout lane_state;
    std::vector<StatementRange> segments;
    bool resumable;
    std::string source;
};

class InterpreterPipeline final : public rhi::PipelineImpl {
  public:
    using rhi::PipelineImpl::PipelineImpl;

    std::shared_ptr<const InterpreterProgram> program;
    std::shared_ptr<DebugTrace> trace;
};

} // namespace runes::interpreter::detail
