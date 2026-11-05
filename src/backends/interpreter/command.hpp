#pragma once

#include <runes/runtime/rhi/command.hpp>

namespace runes::interpreter::internal {

[[nodiscard]] std::expected<void, Error> execute_command(const rhi::RecordedCommand &recorded);

} // namespace runes::interpreter::internal
