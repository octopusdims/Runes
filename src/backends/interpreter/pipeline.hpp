#pragma once

#include <runes/runtime/rhi/pipeline.hpp>
#include "../../execution/program.hpp"

namespace runes::interpreter::internal {

class InterpreterPipeline final : public detail::PipelineImpl {
public:
    std::vector<StatementRange> segments;
};

} // namespace runes::interpreter::internal
