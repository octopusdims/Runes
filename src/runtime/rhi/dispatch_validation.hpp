#pragma once

#include <runes/runtime/rhi/command.hpp>

namespace runes::detail {
[[nodiscard]] std::expected<void, Error> validate_dispatch(const rhi::DispatchCommand &command);
} // namespace runes::detail
