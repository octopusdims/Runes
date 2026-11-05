#pragma once

#include <runes/ir.hpp>
#include <functional>
#include <span>

namespace runes::ir {

// Direct IR frontends may retain aggregate values and projections. This
// legalization runs before executable optimization on every backend.
// Resource parameters retain their complete canonical type and layout.
[[nodiscard]] bool has_aggregate_values(const Function &source) noexcept;
[[nodiscard]] std::shared_ptr<const Function> lower_aggregates(const std::shared_ptr<const Function> &source);

} // namespace runes::ir
