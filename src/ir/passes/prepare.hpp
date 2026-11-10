#pragma once
#include <runes/ir/passes/pipeline.hpp>

namespace runes::ir::detail {
// The caller supplies the validated function and its input metrics.
[[nodiscard]] std::expected<PreparedFunction, Error> prepare_validated_function(std::shared_ptr<const Function>,
                                                                                OptimizationOptions, StageMetrics);
} // namespace runes::ir::detail
