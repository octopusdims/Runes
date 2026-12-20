#include <runes/compiler.hpp>
#include "pipeline.hpp"
#include "core/reachable_blocks.hpp"
#include <runes/backends/cpu_options.hpp>
#include <runes/runtime/rhi/device_interface.hpp>
#include <runes/runtime/diagnostics.hpp>
#ifdef RUNES_BACKEND_RAYTRACING
#include "raytracing.hpp"
#endif
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
namespace runes::cpu::detail {
std::expected<void, Error> dispatch(const rhi::DispatchCommand &command, ThreadPool &pool) {
    auto *pipeline = dynamic_cast<Pipeline *>(command.pipeline.get());
    if (!pipeline)
        return std::unexpected(Error{.code = ErrorCode::invalid_binding, .message = "pipeline is not a CPU pipeline"});
    // Compiling a new captured kernel may snapshot a buffer while this command
    // is running. Serialize those snapshots and host transfers with dispatch,
    // including duplicate bindings, without taking locks in individual lanes.
    std::vector<rhi::BufferState *> resources;
    resources.reserve(command.bindings.size());
    for (const auto &binding : command.bindings)
        if (binding.buffer) resources.push_back(binding.buffer.get());
    std::sort(resources.begin(), resources.end(), std::less<>{});
    resources.erase(std::unique(resources.begin(), resources.end()), resources.end());
    std::vector<std::unique_lock<std::mutex>> resource_locks;
    for (auto *resource : resources) resource_locks.emplace_back(resource->mutex);
    const auto &program = pipeline->program;
    const bool specialized = pipeline->captures_unchanged(command);
    const auto &entries = specialized ? program.specialized_segments : program.segments;
    std::vector<void *> pointers;
    std::vector<std::uint32_t> mip_counts;
    std::vector<std::uint64_t> counts, strides;
    pointers.reserve(command.bindings.size());
    counts.reserve(command.bindings.size());
    strides.reserve(command.bindings.size());
    for (const auto &binding : command.bindings) {
        if (binding.texture && binding.texture->mip_count > 1u) {
            if (mip_counts.empty()) mip_counts.resize(command.bindings.size(), 1u);
            mip_counts[pointers.size()] = binding.texture->mip_count;
        }
        if (binding.kind == ParameterKind::value) {
            // Invocation uses one pointer table for both writable buffers and
            // read-only arguments. Only uniform_read can address these bytes.
            pointers.push_back(const_cast<std::byte *>(binding.value.data()));
            counts.push_back(1);
            strides.push_back(binding.value.size());
        } else if (binding.buffer) {
            pointers.push_back(storage(*binding.buffer).data());
            counts.push_back(binding.buffer->count);
            strides.push_back(binding.buffer->element_size);
        } else if (binding.texture) {
            pointers.push_back(storage(*binding.texture).data());
            counts.push_back(binding.texture->width);
            strides.push_back(binding.texture->height);
        } else if (binding.sampler) {
            pointers.push_back(nullptr);
            counts.push_back(binding.sampler->filter == rhi::Filter::linear ? 1 : 0);
            strides.push_back((binding.sampler->address_u == rhi::AddressMode::repeat ? 1 : 0) |
                              (binding.sampler->address_v == rhi::AddressMode::repeat ? 2 : 0) |
                              (binding.sampler->mip_filter == rhi::Filter::linear ? 4 : 0));
        }
#ifdef RUNES_BACKEND_RAYTRACING
        else if (binding.acceleration_structure) {
            pointers.push_back(acceleration_binding(*binding.acceleration_structure));
            counts.push_back(0);
            strides.push_back(0);
        }
#endif
        else
            return std::unexpected(Error{.code = ErrorCode::unsupported,
                                         .message = "CPU compute does not support acceleration structures"});
    }
    const auto size = command.dispatch, group = command.pipeline->block_size;
    const auto nx = (size.x - 1u) / group.x + 1u;
    const auto ny = (size.y - 1u) / group.y + 1u;
    const auto nz = (size.z - 1u) / group.z + 1u;
    std::atomic_uint32_t failure{0};
    pool.run(std::size_t(nx) * ny * nz, [&](std::size_t index) {
        const DispatchSize gid{static_cast<std::uint32_t>(index % nx), static_cast<std::uint32_t>((index / nx) % ny),
                               static_cast<std::uint32_t>(index / nx / ny)};
        const DispatchSize origin{gid.x * group.x, gid.y * group.y, gid.z * group.z};
        const DispatchSize active{std::min(group.x, size.x - origin.x), std::min(group.y, size.y - origin.y),
                                  std::min(group.z, size.z - origin.z)};
        const auto lanes = static_cast<std::size_t>(active.volume());
        const auto vector_entry = specialized ? program.specialized_vector_entry : program.vector_entry;
        const auto width = program.vector_width;
        const bool independent = vector_entry || (!program.resumable && entries.size() == 1);
        const auto scratch_lanes = independent ? 1 : lanes;
        thread_local std::vector<std::uint32_t> locals, privates, shared;
        locals.assign(scratch_lanes * program.local_words, 0u);
        privates.assign(scratch_lanes * program.private_words, 0u);
        shared.assign(program.shared_words, 0u);
        std::uint32_t status = 0;
        Invocation invocation{
            pointers.data(), counts.data(),
            strides.data(),  {0, 0, 0, size.x, size.y, size.z, 0, 0, 0, gid.x, gid.y, gid.z, group.x, group.y, group.z},
            nullptr,         nullptr,
            shared.data(),   &status, mip_counts.empty() ? nullptr : mip_counts.data()};
        if (vector_entry) {
            // Pack the clipped tile in x-major order, including packets
            // straddling rows. Only a tail packet has inactive lanes.
            std::uint32_t x{}, y{}, z{};
            std::uint32_t ids[96];
            for (std::size_t first = 0; first < lanes; first += width) {
                const auto count = static_cast<std::uint32_t>(std::min<std::size_t>(width, lanes - first));
                if (count < width) std::fill_n(ids, 6 * width, 0u);
                for (unsigned lane = 0; lane < count; ++lane) {
                    ids[lane] = origin.x + x; ids[1 * width + lane] = origin.y + y; ids[2 * width + lane] = origin.z + z;
                    ids[3 * width + lane] = x; ids[4 * width + lane] = y; ids[5 * width + lane] = z;
                    if (++x == active.x) {
                        x = 0;
                        if (++y == active.y) { y = 0; ++z; }
                    }
                }
                vector_entry(&invocation, ids, count);
                if (status) { failure.store(status, std::memory_order_relaxed); return; }
            }
            return;
        }
        if (program.resumable) {
            const auto entry = entries.front();
            while (true) {
                std::size_t lane = 0;
                for (std::uint32_t z = 0; z < active.z; ++z)
                    for (std::uint32_t y = 0; y < active.y; ++y)
                        for (std::uint32_t x = 0; x < active.x; ++x, ++lane) {
                            invocation.ids[0] = origin.x + x;
                            invocation.ids[1] = origin.y + y;
                            invocation.ids[2] = origin.z + z;
                            invocation.ids[6] = x;
                            invocation.ids[7] = y;
                            invocation.ids[8] = z;
                            invocation.locals = locals.data() + lane * program.local_words;
                            invocation.private_memory =
                                privates.empty() ? nullptr : privates.data() + lane * program.private_words;
                            entry(&invocation);
                            if (status) {
                                failure.store(status, std::memory_order_relaxed);
                                return;
                            }
#ifndef NDEBUG
                            if (invocation.locals[program.continuation_word] != locals[program.continuation_word]) {
                                failure.store(5, std::memory_order_relaxed);
                                return;
                            }
#endif
                        }
                if (locals[program.continuation_word] == UINT32_MAX) return;
            }
        }
        for (const auto entry : entries) {
            std::size_t lane = 0;
            for (std::uint32_t z = 0; z < active.z; ++z)
                for (std::uint32_t y = 0; y < active.y; ++y)
                    for (std::uint32_t x = 0; x < active.x; ++x, ++lane) {
                        invocation.ids[0] = origin.x + x;
                        invocation.ids[1] = origin.y + y;
                        invocation.ids[2] = origin.z + z;
                        invocation.ids[6] = x;
                        invocation.ids[7] = y;
                        invocation.ids[8] = z;
                        invocation.locals = locals.empty() ? nullptr :
                            locals.data() + (independent ? 0 : lane) * program.local_words;
                        if (independent && !privates.empty()) std::fill(privates.begin(), privates.end(), 0u);
                        invocation.private_memory =
                            privates.empty() ? nullptr
                                             : privates.data() + (independent ? 0 : lane) * program.private_words;
                        entry(&invocation);
                        if (status) {
                            failure.store(status, std::memory_order_relaxed);
                            return;
                        }
                    }
        }
    });
    if (auto status = failure.load(std::memory_order_relaxed); status)
        return std::unexpected(Error{.code = status == 1u   ? ErrorCode::out_of_bounds
                                             : status == 4u ? ErrorCode::unsupported
                                                            : ErrorCode::execution_failed,
                                     .message = status == 3u ? "CPU kernel loop iteration limit exceeded"
                                                : status == 5u
                                                    ? "CPU kernel reached inconsistent barrier continuations"
                                                    : "CPU kernel failed: status=" + std::to_string(status)});
    return {};
}

std::expected<std::shared_ptr<rhi::PipelineImpl>, Error>
make_pipeline(const std::shared_ptr<rhi::DeviceImpl> &owner, const rhi::ComputeCompileRequest &request,
              const CpuOptions &cpu_options, unsigned vector_width, ProgramCache &cache) {

    const auto &function = request.prepared->function;
    const auto captures = request.captures;
    auto pipeline = std::make_shared<Pipeline>(request);
    std::vector<bool> read(function->parameters.size()), written(function->parameters.size());
    for (const auto &node : function->nodes) {
        if (node.kind == ir::NodeKind::buffer_read || node.kind == ir::NodeKind::buffer_size)
            read.at(node.index) = true;
        if (node.kind == ir::NodeKind::atomic_fetch_add) written.at(node.index) = true;
    }
    const auto reachable = runes::detail::structurally_reachable_blocks(*function);
    for (const auto &block : function->blocks) {
        if (!reachable[block.id]) continue;
        for (const auto &statement : block.statements)
            if (statement.kind == ir::StatementKind::buffer_write) written.at(statement.index) = true;
    }
    for (unsigned i = 0; i < written.size(); ++i)
        if (written[i]) pipeline->written_bindings.push_back(i);
    // Embed only bounded, actually read-only captures. Uniforms stay dynamic,
    // and dispatch checks both updates and aliases with formal outputs.
    std::size_t remaining = std::min<std::size_t>(64 * 1024, request.options.immutable_fact_bytes);
    for (const auto &capture : captures) {
        const auto index = capture.parameter_index;
        if (capture.descriptor.kind != runes::ParameterKind::buffer || !read.at(index) || written.at(index)) continue;
        auto resource = std::dynamic_pointer_cast<Buffer>(capture.resource);
        if (!resource || resource->bytes.empty() || resource->bytes.size() > remaining) continue;
        if (resource->is_immutable() && !resource->has_immutable_contents()) continue;
        const bool aliased_writer = std::any_of(captures.begin(), captures.end(), [&](const auto &other) {
            return written.at(other.parameter_index) && other.resource == resource;
        });
        if (aliased_writer) continue;
        std::scoped_lock resource_lock{resource->mutex};
        pipeline->frozen.push_back({index, resource->count, resource->element_size, resource->bytes});
        remaining -= pipeline->frozen.back().bytes.size();
    }
    const auto load = [&]() -> std::expected<NativeProgram, Error> {
        // An explicit object cache has its own lookup, integrity checks and
        // statistics. Leave that path observable, even on a repeated compile.
        const bool reuse = cpu_options.cache_directory.empty();
        if (reuse) {
            std::scoped_lock lock{cache.mutex};
            auto hit = std::find_if(cache.entries.begin(), cache.entries.end(), [&](const auto &entry) {
                return entry.prepared.lock() == request.prepared && entry.frozen == pipeline->frozen;
            });
            if (auto *d = request.options.diagnostics) d->cpu_program_cache_hit = hit != cache.entries.end();
            if (hit != cache.entries.end()) {
                std::rotate(hit, hit + 1, cache.entries.end());
                const auto &program = cache.entries.back().program;
                if (auto *d = request.options.diagnostics) {
                    d->cpu_effective_vector_width = program.vector_width;
                    d->cpu_selected_vector_width = program.selected_width;
                }
                return program;
            }
        }
        auto program = detail::compile(*function, request.options, cpu_options, pipeline->frozen,
                                       vector_width, request.prepared->preparation_identity);
        if (reuse && program) {
            std::scoped_lock lock{cache.mutex};
            std::erase_if(cache.entries, [](const auto &entry) { return entry.prepared.expired(); });
            if (cache.entries.size() >= 4) cache.entries.erase(cache.entries.begin());
            cache.entries.push_back({request.prepared, pipeline->frozen, *program});
        }
        return program;
    };
    auto program = load();
    if (!program) return std::unexpected(program.error());
    pipeline->owner = owner;
    pipeline->device_id = owner->device_id();
    pipeline->backend = owner->kind();
    pipeline->generated_source = std::move(program->generated_source);
    pipeline->program = std::move(*program);
    return pipeline;
}

} // namespace runes::cpu::detail
