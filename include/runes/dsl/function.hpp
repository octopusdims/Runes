#pragma once
#include <runes/ast/function.hpp>
#include <runes/core/resource_lease.hpp>

namespace runes::dsl {
// A binding table is a function instance. AST definitions may be shared by
// instances with different resources; each call retains its own child table.
struct FunctionBindings {
    std::vector<ResourceLease> captures;
    std::vector<std::shared_ptr<const FunctionBindings>> calls;
};
struct RecordingRegion {
    std::string name;
    std::size_t nodes{};
    double elapsed_ms{};
};
struct RecordingDiagnostics {
    double recording_ms{};
    double validation_ms{};
    std::vector<RecordingRegion> regions;
};
struct Function {
    std::shared_ptr<const ast::Function> ast;
    std::shared_ptr<const FunctionBindings> bindings;
    RecordingDiagnostics diagnostics;
};
} // namespace runes::dsl
