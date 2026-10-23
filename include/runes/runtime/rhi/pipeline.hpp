#pragma once

#include <compare>
#include <atomic>
#include <cstdint>
#include <memory>
#include <string>

#include <runes/ir.hpp>
#include <runes/ir/pipeline.hpp>
#include <runes/runtime/rhi/device_info.hpp>

namespace runes {

struct DispatchSize {
    std::uint32_t x{1};
    std::uint32_t y{1};
    std::uint32_t z{1};

    [[nodiscard]] static constexpr DispatchSize one(std::uint32_t x) noexcept { return {x, 1u, 1u}; }
    [[nodiscard]] static constexpr DispatchSize two(std::uint32_t x, std::uint32_t y) noexcept { return {x, y, 1u}; }
    [[nodiscard]] static constexpr DispatchSize three(std::uint32_t x, std::uint32_t y, std::uint32_t z) noexcept {
        return {x, y, z};
    }
    [[nodiscard]] constexpr std::uint64_t volume() const noexcept { return static_cast<std::uint64_t>(x) * y * z; }
    [[nodiscard]] constexpr auto operator<=>(const DispatchSize &) const = default;
};

using ThreadgroupSize = DispatchSize;

struct CompileOptions {
    bool fast_math{false};
    // Prepare this workgroup variant during compilation. Dispatch may still use
    // another size; backends without specialized variants only validate the hint.
    ThreadgroupSize initial_threadgroup{1, 1, 1};
    bool optimize_ir{true};
    // Vulkan-only lowering; other backends retain their existing local storage.
    bool spirv_immutable_locals{true};
    std::size_t immutable_fact_bytes{64 * 1024};
    // Per region: zero disables value-class bodies; the generic arm remains.
    std::size_t max_specializations_per_region{4};
    std::size_t max_added_nodes{32 * 1024};
    std::size_t max_added_statements{32 * 1024};
    unsigned max_growth_percent{50};
    // Replaced by shared compilation with a hash of immutable facts and policy.
    // Backends include it even when two preparations happen to yield equal IR.
    std::uint64_t preparation_identity{};
    // Optional per-invocation sink; it is neither retained by a pipeline nor
    // part of cache identity. Kernel preparation diagnostics are separate.
    ir::CompilationDiagnostics *diagnostics{};
    [[nodiscard]] constexpr auto operator<=>(const CompileOptions &) const = default;
};

namespace detail {

struct BufferState;
struct ImmutableSpecializationBinding {
    std::uint32_t parameter_index{};
    ir::Type type{};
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
