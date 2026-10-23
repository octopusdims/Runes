#pragma once

#include <runes/ir/recorded_function.hpp>
#include <functional>
#include <span>

namespace runes::ir {

// Source IR retains aggregate values, projections and signatures. This shared
// legalization runs before call expansion and optimization on every backend.
// Resource parameters retain their complete canonical type and layout.
[[nodiscard]] bool has_aggregate_values(const Function &source) noexcept;
[[nodiscard]] std::shared_ptr<const RecordedFunction>
lower_aggregates(const std::shared_ptr<const RecordedFunction> &source);
[[nodiscard]] std::shared_ptr<const Function> lower_aggregates(const std::shared_ptr<const Function> &source);

// Rebuild a typed result from primitive leaves using the caller's allocator.
[[nodiscard]] NodeId compose_aggregate(Type type, std::span<const NodeId> values,
                                       const std::function<NodeId(Node)> &append);

} // namespace runes::ir
