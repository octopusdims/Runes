#pragma once

#include <runes/runtime/rhi/command.hpp>

namespace runes::interpreter::internal {

[[nodiscard]] std::expected<void, Error> execute_dispatch(const detail::DispatchCommand &command);

} // namespace runes::interpreter::internal
