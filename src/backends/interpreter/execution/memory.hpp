#pragma once

#include "value.hpp"

namespace runes::interpreter::internal {

[[nodiscard]] inline std::expected<std::size_t, Error>
checked_index(const Value &index, std::size_t count,
              const ir::Node &node) {
    const auto i = static_cast<std::size_t>(as_u32(index));
    if (i >= count) {
        return std::unexpected(node_error(
            ErrorCode::out_of_bounds,
            "buffer access at index " + std::to_string(i) +
                " exceeds size " + std::to_string(count),
            node));
    }
    return i;
}
} // namespace runes::interpreter::internal
