#pragma once
#include <runes/ast/function.hpp>
#include <runes/core/resource_lease.hpp>

namespace runes::dsl {
// A binding table is a function instance. AST definitions may be shared by
// instances with different resources; each call retains its own child table.
struct CaptureBindings {
    std::vector<ResourceLease> captures;
    std::vector<std::shared_ptr<const CaptureBindings>> calls;
};
struct RecordingDiagnostics {
    double recording_ms{};
    double validation_ms{};
};
struct Recording {
    std::shared_ptr<const ast::Function> function;
    std::shared_ptr<const CaptureBindings> bindings;
    RecordingDiagnostics diagnostics;
};
} // namespace runes::dsl
