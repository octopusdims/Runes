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

    [[nodiscard]] static constexpr DispatchSize one(std::uint32_t x) noexcept {
        return {x, 1u, 1u};
    }
    [[nodiscard]] static constexpr DispatchSize two(std::uint32_t x,
                                                    std::uint32_t y) noexcept {
        return {x, y, 1u};
    }
    [[nodiscard]] static constexpr DispatchSize three(std::uint32_t x,
                                                      std::uint32_t y,
                                                      std::uint32_t z) noexcept {
        return {x, y, z};
    }
    [[nodiscard]] constexpr std::uint64_t volume() const noexcept {
        return static_cast<std::uint64_t>(x) * y * z;
    }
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
    // Optional per-invocation sink; it is neither retained by a pipeline nor
    // part of cache identity. Kernel preparation diagnostics are separate.
    ir::CompilationDiagnostics *diagnostics{};
    [[nodiscard]] constexpr auto operator<=>(const CompileOptions &) const = default;
};

namespace detail {

struct PipelineImpl {
    std::shared_ptr<DeviceImpl> owner;
    DeviceId device_id{0};
    BackendKind backend{BackendKind::interpreter};
    std::shared_ptr<const ir::Function> function;
    // Set by the shared compiler before publishing a pipeline. Atomic because
    // backend caches may return the same pipeline to concurrent compile calls.
    std::atomic<bool> requires_full_threadgroups{false};
    std::string generated_source;
    // Optional matrix instructions actually emitted by the selected backend.
    bool native_tile_matmul{false};
    virtual ~PipelineImpl() = default;
};

} // namespace detail

} // namespace runes
