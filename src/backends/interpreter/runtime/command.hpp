#pragma once

#include <runes/runtime/rhi/command.hpp>

namespace runes::interpreter::internal {

[[nodiscard]] std::expected<void, Error> execute_command(const detail::RecordedCommand &recorded);

} // namespace runes::interpreter::internal
