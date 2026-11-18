#pragma once
#include <runes/runtime/dispatch_size.hpp>
#include <cstddef>

namespace runes {
struct CompilationDiagnostics;

struct CompileOptions {
    bool fast_math{false};
    // Prepare this workgroup variant during compilation. Dispatch may still use
    // another size; backends without specialized variants only validate the hint.
    ThreadgroupSize initial_threadgroup{1, 1, 1};
    bool optimize_ir{true};
    // Experimental structured optimization; disabled by default.
    bool eliminate_dead_private_writes{false};
    bool reuse_region_expressions{false};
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
    CompilationDiagnostics *diagnostics{};
    [[nodiscard]] constexpr auto operator<=>(const CompileOptions &) const = default;
};

} // namespace runes
