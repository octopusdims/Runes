#pragma once

#include <runes/runtime/capture_binding.hpp>
#include <runes/runtime/compile_options.hpp>

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include <runes/ir.hpp>
#include <runes/runtime/rhi/device_info.hpp>

namespace runes {
namespace compiler { struct PreparedEntry; }

namespace rhi {

struct BufferState;
struct ImmutableSpecializationBinding {
    std::uint32_t parameter_index{};
    runes::Type type{};
    std::size_t count{}, element_size{};
    std::vector<std::uint32_t> words;
};

// Runtime has validated and prepared the IR. The captures and diagnostics
// sink are borrowed for the duration of the backend compilation.
struct ComputeCompileRequest {
    std::shared_ptr<const compiler::PreparedEntry> prepared;
    CompileOptions options;
    std::span<const CaptureBinding> captures;
    std::shared_ptr<const std::vector<ImmutableSpecializationBinding>> immutable_bindings;
};

struct PipelineImpl {
    explicit PipelineImpl(const ComputeCompileRequest &request);

    std::shared_ptr<DeviceImpl> owner;
    DeviceId device_id{0};
    BackendKind backend{BackendKind::interpreter};
    const std::shared_ptr<const compiler::PreparedEntry> prepared;
    const std::shared_ptr<const ir::Function> function;
    // Actual IR effects for scheduling, distinct from the binding contract.
    const std::vector<ResourceAccess> parameter_access;
    const ThreadgroupSize block_size;
    const bool requires_full_threadgroups;
    // Equivalent immutable contents can reuse a cached pipeline with different
    // resource identities. These requirements are installed at construction.
    const std::shared_ptr<const std::vector<ImmutableSpecializationBinding>> immutable_bindings;
    std::string generated_source;
    std::string profile_id;
    // Optional matrix instructions actually emitted by the selected backend.
    bool native_tile_matmul{false};
    virtual ~PipelineImpl() = default;
};

} // namespace rhi

} // namespace runes
