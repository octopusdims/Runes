#pragma once

#include <runes/runtime/rhi/pipeline.hpp>
#include "../../execution/program.hpp"

namespace runes::interpreter::internal {

class InterpreterPipeline final : public detail::PipelineImpl {
public:
    std::vector<StatementRange> segments;
    bool resumable{false};
};

} // namespace runes::interpreter::internal
