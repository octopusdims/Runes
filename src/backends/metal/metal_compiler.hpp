#pragma once

#include "metal_resource.hpp"
#include "core/recent_programs.hpp"
#include <mutex>
#include <map>
#include <span>

namespace runes::metal::detail {

class MetalCompiler {
    std::mutex _cache_mutex;
    using Key = std::pair<std::uint64_t, bool>;
    struct Artifact {
        MetalProgram program;
        std::string source;
        bool native_tile_matmul;
    };
    std::map<Key, std::weak_ptr<MetalPipeline>> _cache;
    runes::detail::RecentPrograms<Key, Artifact> _recent;

  public:
    [[nodiscard]] std::expected<std::shared_ptr<rhi::PipelineImpl>, Error>
    compile(std::shared_ptr<rhi::DeviceImpl> owner, id<MTLDevice> device, const rhi::ComputeCompileRequest &request,
            bool force_argument_buffer = false);
};

[[nodiscard]] std::expected<std::shared_ptr<MetalPipeline>, Error>
specialize_aliases(std::shared_ptr<MetalPipeline> pipeline, std::span<const rhi::ResourceBinding> bindings);

} // namespace runes::metal::detail
