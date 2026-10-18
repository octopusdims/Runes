#pragma once
#include "compiler.hpp"
#include "resource.hpp"
#include "thread_pool.hpp"
#include <runes/ir/recorded_function.hpp>
#include <runes/runtime/rhi/command.hpp>
namespace runes::cpu::internal {
struct Pipeline final : detail::PipelineImpl {
    NativeProgram program;
    std::vector<FrozenBuffer> frozen;
    std::vector<std::shared_ptr<Buffer>> frozen_resources;
    std::vector<unsigned> written_bindings;

    bool captures_unchanged(const detail::DispatchCommand &command) const {
        if (frozen.empty()) return false;
        for (std::size_t i = 0; i < frozen.size(); ++i) {
            const auto &snapshot = frozen[i];
            const auto &resource = frozen_resources[i];
            const auto &binding = command.bindings.at(snapshot.binding);
            if (binding.buffer != resource || resource->count != snapshot.count ||
                resource->element_size != snapshot.stride || resource->bytes != snapshot.bytes)
                return false;
            for (const auto writer : written_bindings)
                if (command.bindings.at(writer).buffer == resource) return false;
        }
        return true;
    }
};

std::expected<void, Error> dispatch(const detail::DispatchCommand &, ThreadPool &);
std::expected<std::shared_ptr<detail::PipelineImpl>, Error>
make_pipeline(const std::shared_ptr<detail::DeviceImpl> &owner, std::shared_ptr<const ir::Function> function,
              CompileOptions options, const CpuOptions &cpu_options, std::span<const ir::CapturedResource> captures,
              unsigned vector_width);

} // namespace runes::cpu::internal
