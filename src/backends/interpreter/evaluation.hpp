#pragma once

#include "context.hpp"

namespace runes::interpreter::detail {

[[nodiscard]] std::expected<Value, Error> evaluate(ir::NodeId id, LaneContext &context);

} // namespace runes::interpreter::detail
