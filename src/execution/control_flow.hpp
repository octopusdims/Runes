#pragma once

#include "context.hpp"
#include <limits>

namespace runes::interpreter::internal {

enum class Signal : std::uint8_t { none, break_, continue_, return_ };

[[nodiscard]] std::expected<Signal, Error>
execute_block(ir::BlockId block_id, LaneContext &context,
              std::size_t begin = 0u,
              std::size_t end = std::numeric_limits<std::size_t>::max());

} // namespace runes::interpreter::internal
