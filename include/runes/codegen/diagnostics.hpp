#pragma once
#include <cstddef>

namespace runes::codegen {
// Backend-local storage decisions, separate from logical IR private arrays.
struct LocalStorageDiagnostics {
    bool supported{}, enabled{}, control_flow_fallback{};
    std::size_t eligible{}, lowered{}, retained{}, mutable_locals{}, function_variables{};
};
} // namespace runes::codegen
