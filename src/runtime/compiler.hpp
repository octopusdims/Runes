#pragma once
#include <runes/runtime/entry.hpp>
#include <runes/runtime/rhi/device_interface.hpp>
namespace runes::detail {
// Shared runtime adapter: resource checks and facts precede the pure compiler.
[[nodiscard]] std::expected<rhi::ComputeCompileRequest, Error> prepare_entry(
    rhi::DeviceImpl &device, compiler::EntrySource source, const ir::EntryLayout *layout,
    std::span<const CaptureBinding> captures, std::size_t explicit_count, CompileOptions options,
    dsl::RecordingDiagnostics recording = {});
}
