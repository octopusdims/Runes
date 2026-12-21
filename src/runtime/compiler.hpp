#pragma once
#include <runes/runtime/entry.hpp>
#include <runes/runtime/rhi/device_interface.hpp>
namespace runes::detail {
struct ResolvedBindings {
    std::optional<ir::EntryLayout> layout;
    std::vector<CaptureBinding> captures;
    double validation_ms{};
};
// Validate external ASTs and resolve all aliases before any cache lookup.
[[nodiscard]] std::expected<ResolvedBindings, Error> resolve_bindings(const dsl::Function &recording);

// Shared runtime adapter: resource checks and facts precede the pure compiler.
[[nodiscard]] std::expected<rhi::ComputeCompileRequest, Error> prepare_entry(
    rhi::DeviceImpl &device, compiler::EntrySource source, const ir::EntryLayout *layout,
    std::span<const CaptureBinding> captures, std::size_t explicit_count, CompileOptions options,
    dsl::RecordingDiagnostics recording = {});
}
