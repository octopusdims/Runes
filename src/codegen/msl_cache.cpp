#include "compute_cache.hpp"

namespace runes::codegen::detail {
std::expected<MslArtifact, Error>
cached_msl(runes::detail::ShaderDiskCache *cache, const ir::Function &f, std::uint64_t identity,
           const MslOptions &options, runes::detail::ArtifactStats &stats) {
    return runes::detail::cached_artifact(
        cache, ".rnmsl", stats,
        [&](runes::detail::ArtifactWriter &key) {
            key.program("compute-msl/2", f, identity);
            key.byte(options.force_argument_buffer);
            key.byte(options.native_tile_matmul);
            key.word(options.threadgroup_size);
            key.integer(std::uint64_t{options.max_shared_bytes});
            key.byte(options.fast_math);
        },
        [&](runes::detail::ArtifactReader &r) {
            // Rebuild reflection from live parameter types, never from device pointers.
            auto layout = msl_binding_layout(f, options.force_argument_buffer);
            r.require(layout.has_value());
            MslArtifact result{r.string(), std::move(*layout), r.boolean(), r.boolean()};
            r.require(!result.source.empty() && (!result.uses_tile_matmul || options.native_tile_matmul));
            return result;
        },
        [&] { return compile_msl(f, options); },
        [](runes::detail::ArtifactWriter &w, const MslArtifact &a) {
            w.string(a.source);
            w.byte(a.uses_float_atomic_add);
            w.byte(a.uses_tile_matmul);
        });
}
} // namespace runes::codegen::detail
