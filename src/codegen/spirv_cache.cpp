#include "compute_cache.hpp"

namespace runes::codegen::detail {
namespace {
void write_artifact(runes::detail::ArtifactWriter &w, const SpirvArtifact &a) {
    w.words(a.words);
    w.string(a.assembly);
    w.count(a.parameters.size());
    for (const auto &p : a.parameters) {
        w.word(p.binding);
        w.byte(static_cast<std::uint8_t>(p.kind));
        w.count(p.element_stride);
        w.count(p.column_stride);
        w.byte(p.byte_boolean);
    }
    w.word(a.metadata_binding);
    w.word(a.descriptor_set);
    for (auto id : a.local_size_specialization_ids) w.word(id);
    const auto &s = a.local_storage;
    w.byte(s.supported);
    w.byte(s.enabled);
    w.byte(s.control_flow_fallback);
    w.count(s.eligible);
    w.count(s.lowered);
    w.count(s.retained);
    w.count(s.mutable_locals);
    w.count(s.function_variables);
    w.byte(a.uses_float_atomic_add);
    w.byte(a.uses_tile_matmul);
    w.byte(a.uses_strict_float32);
    w.word(a.value_words);
    w.byte(a.uses_push_constants);
}

SpirvArtifact read_artifact(runes::detail::ArtifactReader &r, const ir::Function &f, const SpirvOptions &options) {
    SpirvArtifact a;
    a.words = r.words();
    a.assembly = r.string();
    r.require(a.words.size() >= 5 && a.words.front() == 0x07230203 && !a.assembly.empty());
    r.require(r.count(14) == f.parameters.size());
    // The request key already includes all parameter types and access modes.
    // Rebind their current layouts instead of deserializing type pointers.
    for (const auto &p : f.parameters) {
        auto &binding = a.parameters.emplace_back();
        binding.binding = r.word();
        binding.kind = r.enumeration(SpirvResourceKind::value);
        binding.element_type = p.element_type;
        binding.access = p.access;
        binding.element_stride = r.word();
        binding.column_stride = r.word();
        binding.byte_boolean = r.boolean();
        binding.texture_count = p.texture_count;
        r.require((binding.kind == SpirvResourceKind::value) == (p.kind == ParameterKind::value));
        if (p.kind != ParameterKind::value) r.require(binding.binding == a.parameters.size() - 1);
    }
    a.metadata_binding = r.word();
    a.descriptor_set = r.word();
    r.require(a.metadata_binding == f.parameters.size() && a.descriptor_set == 0);
    for (auto &id : a.local_size_specialization_ids) id = r.word();
    auto &s = a.local_storage;
    s.supported = r.boolean();
    s.enabled = r.boolean();
    s.control_flow_fallback = r.boolean();
    s.eligible = r.word();
    s.lowered = r.word();
    s.retained = r.word();
    s.mutable_locals = r.word();
    s.function_variables = r.word();
    a.uses_float_atomic_add = r.boolean();
    a.uses_tile_matmul = r.boolean();
    a.uses_strict_float32 = r.boolean();
    a.value_words = r.word();
    a.uses_push_constants = r.boolean();
    r.require(!a.uses_tile_matmul || options.native_tile_matmul.has_value());
    r.require(!a.uses_push_constants || a.value_words <= options.max_push_constant_bytes / 4);
    return a;
}
} // namespace

std::expected<SpirvArtifact, Error>
cached_spirv(runes::detail::ShaderDiskCache *cache, const ir::Function &f, std::uint64_t identity,
             const SpirvOptions &options, runes::detail::ArtifactStats &stats) {
    return runes::detail::cached_artifact(
        cache, ".rnspv", stats,
        [&](runes::detail::ArtifactWriter &key) {
            key.program("compute-spirv-vulkan1.3/1", f, identity);
            key.byte(options.fast_math);
            key.byte(options.immutable_locals);
            key.word(options.max_push_constant_bytes);
            key.byte(options.disassemble);
            key.byte(options.native_tile_matmul.has_value());
            if (auto &tile = options.native_tile_matmul) {
                key.word(tile->m);
                key.word(tile->n);
                key.word(tile->k);
                key.word(tile->subgroup_size);
                key.word(tile->threadgroup_size);
                key.integer(std::uint64_t{tile->max_shared_bytes});
            }
        },
        [&](runes::detail::ArtifactReader &r) { return read_artifact(r, f, options); },
        [&] { return compile_spirv(f, options); }, write_artifact);
}
} // namespace runes::codegen::detail
