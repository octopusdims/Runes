#pragma once

#include "metal_resource.hpp"
#include <mutex>
#include <unordered_map>

namespace runes::metal {

class MetalCompiler {
    std::mutex _cache_mutex;
    std::unordered_map<std::uint64_t, std::weak_ptr<MetalPipeline>> _cache;

  public:
    [[nodiscard]] std::expected<std::shared_ptr<detail::PipelineImpl>, Error>
    compile(std::shared_ptr<detail::DeviceImpl> owner, id<MTLDevice> device,
            std::shared_ptr<const ir::Function> function, CompileOptions options);
};

} // namespace runes::metal
