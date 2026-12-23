#pragma once

#include "core/artifact_cache.hpp"
#include <runes/compiler.hpp>

namespace runes::compiler {
// The public resource-free prepare_entry API remains independent of runtime
// persistence. The device passes its private cache to this compute-only path.
std::expected<PreparedEntry, Error> prepare_cached_entry(const PrepareRequest &request,
                                                        runes::detail::ShaderDiskCache *cache,
                                                        runes::detail::ArtifactStats &stats);
std::expected<ir::PreparedFunction, Error>
prepare_cached_ir(const PreparedEntry &entry, const ir::OptimizationOptions &options,
                  runes::detail::ShaderDiskCache *cache, runes::detail::ArtifactStats &stats);

} // namespace runes::compiler
