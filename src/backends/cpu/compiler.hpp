#pragma once

#include <expected>
#include <span>
#include <memory>
#include <runes/error.hpp>
#include <runes/runtime/rhi/pipeline.hpp>

namespace runes::detail { class ShaderDiskCache; }

namespace runes::cpu {
struct CpuOptions;
}

namespace runes::cpu::detail {

// Explicit, pointer-only C ABI between generated code and the runtime. Resource
// storage stays owned by the command list until its completion is published.
struct Invocation {
    void **buffers;
    std::uint64_t *counts;
    std::uint64_t *strides;
    std::uint32_t ids[15]; // global, dispatch, local, group, group-size
    std::uint32_t *locals;
    std::uint32_t *private_memory;
    std::uint32_t *shared_memory;
    std::uint32_t *status;
    const std::uint32_t *mip_counts;
};
using Entry = void (*)(Invocation *);
// Six SoA vectors contain the global and local IDs, followed by an active count.
using VectorEntry = void (*)(Invocation *, const std::uint32_t *lane_ids, std::uint32_t count);
void sample_level(Invocation *, unsigned texture, unsigned sampler, float u, float v, float lod,
                  float *result) noexcept;
void trace_ray(Invocation *, unsigned binding, const float *ray, std::uint32_t mask, std::uint32_t any_hit,
               std::uint32_t *result) noexcept;
void trace_simd(Invocation *, unsigned binding, const float *rays, const std::uint32_t *masks,
                 std::uint32_t active, std::uint32_t any_hit, unsigned width, std::uint32_t *result) noexcept;

struct NativeProgram {
    unsigned vector_width{1}, selected_width{1};
    std::shared_ptr<void> executable;
    std::vector<Entry> segments;
    std::vector<Entry> specialized_segments;
    VectorEntry vector_entry{}, specialized_vector_entry{};
    std::size_t local_words{}, private_words{}, shared_words{};
    // Nested-barrier kernels have one native entry. Its continuation word is
    // zero initially, a static barrier ID on yield, and UINT32_MAX on completion.
    bool resumable{};
    std::size_t continuation_word{};
    std::size_t artifact_bytes{};
    std::string generated_source;
};

struct FrozenBuffer {
    unsigned binding{};
    std::uint64_t count{}, stride{};
    std::vector<std::byte> bytes;
    bool operator==(const FrozenBuffer &) const = default;
};

[[nodiscard]] std::expected<NativeProgram, Error> compile(const ir::Function &, CompileOptions, const CpuOptions &,
                                                          std::span<const FrozenBuffer> = {}, unsigned vector_width = 0,
                                                          std::uint64_t preparation_identity = 0,
                                                          std::shared_ptr<runes::detail::ShaderDiskCache> disk = {});

} // namespace runes::cpu::detail
