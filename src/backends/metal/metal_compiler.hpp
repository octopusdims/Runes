#pragma once

#include "metal_resource.hpp"
#include <mutex>
#include <map>
#include <span>

namespace runes::metal::detail {

class MetalCompiler {
    std::mutex _cache_mutex;
    std::map<std::pair<std::uint64_t, bool>, std::weak_ptr<MetalPipeline>> _cache;

  public:
    [[nodiscard]] std::expected<std::shared_ptr<rhi::PipelineImpl>, Error>
    compile(std::shared_ptr<rhi::DeviceImpl> owner, id<MTLDevice> device, std::shared_ptr<const ir::Function> function,
            CompileOptions options, bool force_argument_buffer = false);
};

[[nodiscard]] std::expected<std::shared_ptr<MetalPipeline>, Error>
specialize_aliases(std::shared_ptr<MetalPipeline> pipeline, std::span<const rhi::ResourceBinding> bindings);

} // namespace runes::metal::detail
