#pragma once

#include "context.hpp"
#include <limits>

namespace runes::interpreter::internal {

enum class Signal : std::uint8_t { none, break_, continue_, return_ };

// Only kernels with nested barriers use these frames. A loop frame captures
// its for-loop bounds once and survives any number of workgroup rendezvous.
struct ContinuationFrame {
    ir::BlockId block{ir::invalid_block};
    std::size_t next{};
    const ir::Statement *loop{};
    std::uint32_t counter{}, end{}, step{};
    bool entered{};
};
struct LaneContinuation {
    std::vector<ContinuationFrame> frames;
};

// Returns the barrier reached, or nullptr when the lane has completed.
[[nodiscard]] std::expected<const ir::Statement *, Error>
resume_lane(LaneContext &context, LaneContinuation &continuation);

[[nodiscard]] std::expected<Signal, Error>
execute_block(ir::BlockId block_id, LaneContext &context,
              std::size_t begin = 0u,
              std::size_t end = std::numeric_limits<std::size_t>::max());

} // namespace runes::interpreter::internal
