#pragma once

#include <runes/runtime.hpp>
#include <runes/debug/trace.hpp>

namespace runes::interpreter {

[[nodiscard]] Device create_device();
[[nodiscard]] Device create_debug_device(std::shared_ptr<DebugTrace> trace);

} // namespace runes::interpreter
