#pragma once
#include "compiler.hpp"
#include "core/compile_cache.hpp"
#include "core/shader_disk_cache.hpp"
#include "resource.hpp"
#include "thread_pool.hpp"
#include <runes/runtime/rhi/command.hpp>
namespace runes::cpu::detail {
// Keep executable code independent of the pipeline and its owning device.
// A prepared program can have many snapshots of mutable captured buffers.
struct ProgramLookup {
    const std::shared_ptr<const compiler::PreparedEntry> &prepared;
    const std::vector<FrozenBuffer> &frozen;
};
struct ProgramKey {
    std::weak_ptr<const compiler::PreparedEntry> prepared;
    std::vector<FrozenBuffer> frozen;
    explicit ProgramKey(const ProgramLookup &lookup) : prepared{lookup.prepared}, frozen{lookup.frozen} {}
    bool operator==(const ProgramLookup &lookup) const {
        return prepared.lock() == lookup.prepared && frozen == lookup.frozen;
    }
};
struct ProgramCache {
    runes::detail::CompileCache<ProgramKey, std::shared_ptr<const NativeProgram>, 4> programs;
    std::shared_ptr<runes::detail::ShaderDiskCache> disk;

    explicit ProgramCache(const CpuOptions &options);
};

struct Pipeline final : rhi::PipelineImpl {
    using rhi::PipelineImpl::PipelineImpl;

    std::shared_ptr<const NativeProgram> program;
    std::vector<FrozenBuffer> frozen;
    std::vector<unsigned> written_bindings;

    bool captures_unchanged(const rhi::DispatchCommand &command) const {
        if (frozen.empty()) return false;
        for (const auto &snapshot : frozen) {
            // Validate the live binding under the dispatch locks. The compiled
            // snapshot never needs to own the original host allocation.
            const auto &binding = command.bindings.at(snapshot.binding);
            const auto *resource = dynamic_cast<const Buffer *>(binding.buffer.get());
            if (!resource || resource->count != snapshot.count ||
                resource->element_size != snapshot.stride || resource->bytes != snapshot.bytes)
                return false;
            for (const auto writer : written_bindings)
                if (command.bindings.at(writer).buffer == binding.buffer) return false;
        }
        return true;
    }
};

std::expected<void, Error> dispatch(const rhi::DispatchCommand &, ThreadPool &);
std::expected<std::shared_ptr<rhi::PipelineImpl>, Error>
make_pipeline(const std::shared_ptr<rhi::DeviceImpl> &owner, const rhi::ComputeCompileRequest &request,
              const CpuOptions &cpu_options, unsigned vector_width, ProgramCache &cache);

} // namespace runes::cpu::detail
