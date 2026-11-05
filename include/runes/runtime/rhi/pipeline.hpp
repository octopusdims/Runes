#pragma once

#include <runes/runtime/compile_options.hpp>
#include <runes/runtime/dispatch_size.hpp>
#include <runes/runtime/diagnostics.hpp>

#include <compare>
#include <atomic>
#include <cstdint>
#include <memory>
#include <string>

#include <runes/ir.hpp>
#include <runes/ir/passes/pipeline.hpp>
#include <runes/runtime/rhi/device_info.hpp>

namespace runes {

namespace detail {

struct BufferState;
struct ImmutableSpecializationBinding {
    std::uint32_t parameter_index{};
    runes::Type type{};
    std::size_t count{}, element_size{};
    std::shared_ptr<const BufferState> buffer;
};

struct PipelineImpl {
    std::shared_ptr<DeviceImpl> owner;
    DeviceId device_id{0};
    BackendKind backend{BackendKind::interpreter};
    std::shared_ptr<const ir::Function> function;
    // Set by the shared compiler before publishing a pipeline. Atomic because
    // backend caches may return the same pipeline to concurrent compile calls.
    std::atomic<bool> requires_full_threadgroups{false};
    // Published once before a compile request returns. Equivalent immutable
    // contents may share a cache entry without sharing host object identity.
    // Use shared_ptr's atomic free functions for libc++ implementations without
    // the C++20 atomic<shared_ptr> specialization.
    std::shared_ptr<const std::vector<ImmutableSpecializationBinding>> immutable_bindings;
    std::string generated_source;
    // Optional matrix instructions actually emitted by the selected backend.
    bool native_tile_matmul{false};
    virtual ~PipelineImpl() = default;
};

} // namespace detail

} // namespace runes
