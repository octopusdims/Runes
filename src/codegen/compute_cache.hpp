#pragma once

#include "core/artifact_cache.hpp"
#include <runes/codegen/msl.hpp>
#include <runes/codegen/spirv.hpp>

namespace runes::codegen::detail {

// Only the validated runtime compute path can cache backend artifacts. Public
// offline codegen and graphics pipelines keep their original validation paths.
std::expected<SpirvArtifact, Error>
cached_spirv(runes::detail::ShaderDiskCache *cache, const ir::Function &function, std::uint64_t identity,
             const SpirvOptions &options, runes::detail::ArtifactStats &stats);
std::expected<MslArtifact, Error>
cached_msl(runes::detail::ShaderDiskCache *cache, const ir::Function &function, std::uint64_t identity,
           const MslOptions &options, runes::detail::ArtifactStats &stats);

} // namespace runes::codegen::detail
