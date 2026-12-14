#pragma once

#include <cstdint>

namespace runes {
// Preserve constrains Runes' output. The native driver still owns final code generation.
enum class CallPolicy : std::uint8_t { Auto, Inline, Preserve };
} // namespace runes
