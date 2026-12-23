#pragma once

#include "metal_resource.hpp"
#include "core/recent_programs.hpp"
#include "core/shader_disk_cache.hpp"
#include <span>

namespace runes::metal::detail {

class MetalCompiler {
    using Key = std::pair<std::uint64_t, bool>;
    runes::detail::RecentPrograms<Key, MetalProgram, MetalPipeline> _recent;
    runes::detail::ShaderDiskCache _disk;

  public:
    explicit MetalCompiler(ShaderCacheOptions options) : _disk(std::move(options), ".rnmetal") {}
    runes::detail::ShaderDiskCache *disk_cache() noexcept { return _disk.enabled() ? &_disk : nullptr; }
    [[nodiscard]] std::expected<std::shared_ptr<rhi::PipelineImpl>, Error>
    compile(std::shared_ptr<rhi::DeviceImpl> owner, id<MTLDevice> device, const rhi::ComputeCompileRequest &request,
            bool force_argument_buffer = false);
};

[[nodiscard]] std::expected<std::shared_ptr<MetalPipeline>, Error>
specialize_aliases(std::shared_ptr<MetalPipeline> pipeline, std::span<const rhi::ResourceBinding> bindings);

} // namespace runes::metal::detail
