#include "compiler.hpp"
#include "thread_pool.hpp"
#include <runes/cpu.hpp>
#include <runes/ir/recorded_function.hpp>
#ifdef RUNES_BACKEND_RAYTRACING
#include "raytracing.hpp"
#endif

#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <deque>

namespace runes::cpu::internal {
void sample_level(Invocation *call, unsigned texture, unsigned sampler, float input_u, float input_v, float lod,
                  float *result) noexcept {
    if (lod != 0.0f) {
        *call->status = 4;
        return;
    }
#ifndef NDEBUG
    if (!std::isfinite(input_u) || !std::isfinite(input_v)) {
        *call->status = 2;
        return;
    }
#endif
    const auto width = call->counts[texture], height = call->strides[texture];
    const bool repeat_u = (call->strides[sampler] & 1u) != 0;
    const bool repeat_v = (call->strides[sampler] & 2u) != 0;
    auto address = [](float x, bool repeat) { return repeat ? x - std::floor(x) : std::clamp(x, 0.0f, 1.0f); };
    auto index = [](std::int64_t i, std::uint64_t extent, bool repeat) {
        const auto n = static_cast<std::int64_t>(extent);
        return repeat ? (i % n + n) % n : std::clamp(i, std::int64_t{0}, n - 1);
    };
    auto load = [&](std::int64_t x, std::int64_t y, unsigned lane) {
        const auto offset = (index(y, height, repeat_v) * width + index(x, width, repeat_u)) * 4 + lane;
        float value;
        std::memcpy(&value, static_cast<std::byte *>(call->buffers[texture]) + offset * sizeof(float), sizeof(float));
        return value;
    };
    const double u = address(input_u, repeat_u), v = address(input_v, repeat_v);
    if (call->counts[sampler] == 0) {
        for (unsigned c = 0; c < 4; ++c)
            result[c] = load(static_cast<std::int64_t>(u * width), static_cast<std::int64_t>(v * height), c);
    } else {
        const auto fx = u * width - 0.5, fy = v * height - 0.5;
        const auto x = static_cast<std::int64_t>(std::floor(fx)), y = static_cast<std::int64_t>(std::floor(fy));
        const auto tx = static_cast<float>(fx - x), ty = static_cast<float>(fy - y);
        for (unsigned c = 0; c < 4; ++c)
            result[c] = std::lerp(std::lerp(load(x, y, c), load(x + 1, y, c), tx),
                                  std::lerp(load(x, y + 1, c), load(x + 1, y + 1, c), tx), ty);
    }
}
namespace {

struct CpuBuffer final : detail::BufferState {
    std::vector<std::byte> bytes;
    explicit CpuBuffer(std::size_t size) : bytes(size) {}
};
struct CpuTexture final : detail::TextureState {
    std::vector<std::byte> bytes;
    explicit CpuTexture(std::size_t size) : bytes(size) {}
};
struct CpuPipeline final : detail::PipelineImpl {
    NativeProgram program;
    std::vector<FrozenBuffer> frozen;
    std::vector<std::shared_ptr<CpuBuffer>> frozen_resources;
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

std::span<std::byte> storage(detail::BufferState &state) {
    auto *buffer = dynamic_cast<CpuBuffer *>(&state);
    if (!buffer) throw std::invalid_argument("resource is not a CPU buffer");
    return buffer->bytes;
}
std::span<std::byte> storage(detail::TextureState &state) {
    auto *texture = dynamic_cast<CpuTexture *>(&state);
    if (!texture) throw std::invalid_argument("resource is not a CPU texture");
    return texture->bytes;
}

std::expected<void, Error> dispatch(const detail::DispatchCommand &command, ThreadPool &pool) {
    auto *pipeline = dynamic_cast<CpuPipeline *>(command.pipeline.get());
    if (!pipeline)
        return std::unexpected(Error{.code = ErrorCode::invalid_binding, .message = "pipeline is not a CPU pipeline"});
    // Compiling a new captured kernel may snapshot a buffer while this command
    // is running. Serialize those snapshots and host transfers with dispatch,
    // including duplicate bindings, without taking locks in individual lanes.
    std::vector<detail::BufferState *> resources;
    for (const auto &binding : command.bindings)
        if (binding.buffer) resources.push_back(binding.buffer.get());
    std::sort(resources.begin(), resources.end(), std::less<>{});
    resources.erase(std::unique(resources.begin(), resources.end()), resources.end());
    std::vector<std::unique_lock<std::mutex>> resource_locks;
    for (auto *resource : resources) resource_locks.emplace_back(resource->mutex);
    const auto &program = pipeline->program;
    const auto &entries = pipeline->captures_unchanged(command) ? program.specialized_segments : program.segments;
    std::vector<void *> pointers;
    std::vector<std::uint64_t> counts, strides;
    for (const auto &binding : command.bindings) {
        if (binding.buffer) {
            pointers.push_back(storage(*binding.buffer).data());
            counts.push_back(binding.buffer->count);
            strides.push_back(binding.buffer->element_size);
        } else if (binding.texture) {
            pointers.push_back(storage(*binding.texture).data());
            counts.push_back(binding.texture->width);
            strides.push_back(binding.texture->height);
        } else if (binding.sampler) {
            pointers.push_back(nullptr);
            counts.push_back(binding.sampler->filter == detail::Filter::linear ? 1 : 0);
            strides.push_back((binding.sampler->address_u == detail::AddressMode::repeat ? 1 : 0) |
                              (binding.sampler->address_v == detail::AddressMode::repeat ? 2 : 0));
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
    const auto size = command.dispatch, group = command.threadgroup;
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
        const bool independent = !program.resumable && entries.size() == 1;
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
            shared.data(),   &status};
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
                        invocation.locals = locals.empty() ? nullptr : locals.data() + lane * program.local_words;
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

std::expected<void, Error> execute(const detail::RecordedCommand &recorded, ThreadPool &pool) {
    return std::visit(
        [&](const auto &command) -> std::expected<void, Error> {
            using T = std::decay_t<decltype(command)>;
            if constexpr (std::same_as<T, detail::DispatchCommand>) {
                return dispatch(command, pool);
            } else if constexpr (std::same_as<T, detail::BufferCopyCommand>) {
                auto target = storage(*command.target), source = storage(*command.source);
                auto copy = [&] {
                    if (command.count)
                        std::memmove(target.data() + command.target_offset * command.target->element_size,
                                     source.data() + command.source_offset * command.source->element_size,
                                     command.count * command.source->element_size);
                };
                if (command.source == command.target) {
                    std::scoped_lock lock{command.source->mutex};
                    copy();
                } else {
                    std::scoped_lock lock{command.source->mutex, command.target->mutex};
                    copy();
                }
            } else if constexpr (std::same_as<T, detail::BufferUploadCommand> ||
                                 std::same_as<T, detail::TextureUploadCommand>) {
                auto target = storage(*command.target);
                std::size_t offset = 0;
                if constexpr (std::same_as<T, detail::BufferUploadCommand>) offset = command.offset;
                std::scoped_lock lock{command.target->mutex};
                if (!command.data.empty())
                    std::memcpy(target.data() + offset, command.data.data(), command.data.size());
            } else if constexpr (std::same_as<T, detail::BufferDownloadCommand> ||
                                 std::same_as<T, detail::TextureDownloadCommand>) {
                auto source = storage(*command.source);
                std::size_t offset = 0;
                if constexpr (std::same_as<T, detail::BufferDownloadCommand>) offset = command.offset;
                std::scoped_lock lock{command.source->mutex};
                if (!command.result->bytes.empty())
                    std::memcpy(command.result->bytes.data(), source.data() + offset, command.result->bytes.size());
            } else
                return std::unexpected(Error{.code = ErrorCode::unsupported,
                                             .message = "CPU backend does not support native extension commands"});
            return {};
        },
        recorded);
}

class CpuStream final : public detail::StreamImpl {
    struct Work {
        detail::CommandList commands;
        std::shared_ptr<detail::Completion> completion;
    };
    struct Queue {
        std::mutex mutex;
        std::condition_variable ready;
        std::deque<Work> work;
        bool stopped{};
    };
    DeviceId _device;
    std::shared_ptr<Queue> _queue{std::make_shared<Queue>()};
    std::thread _worker;

  public:
    CpuStream(DeviceId device, std::shared_ptr<ThreadPool> pool)
        : _device(device), _worker([queue = _queue, pool = std::move(pool)] {
              for (;;) {
                  Work work;
                  {
                      std::unique_lock lock{queue->mutex};
                      queue->ready.wait(lock, [&] { return queue->stopped || !queue->work.empty(); });
                      if (queue->work.empty()) return;
                      work = std::move(queue->work.front());
                      queue->work.pop_front();
                  }
                  std::expected<void, Error> result;
                  try {
                      for (const auto &dependency : work.commands.waits) {
                          result = dependency->wait();
                          if (!result) break;
                      }
                      if (result)
                          for (const auto &command : work.commands.commands) {
                              result = execute(command, *pool);
                              if (!result) break;
                          }
                  } catch (const std::exception &error) {
                      result = std::unexpected(Error{.code = ErrorCode::execution_failed, .message = error.what()});
                  }
                  work.completion->finish(std::move(result));
              }
          }) {}
    ~CpuStream() override {
        {
            std::scoped_lock lock{_queue->mutex};
            _queue->stopped = true;
        }
        _queue->ready.notify_all();
        if (_worker.get_id() == std::this_thread::get_id())
            _worker.detach();
        else
            _worker.join();
    }
    std::expected<std::shared_ptr<detail::Completion>, Error> enqueue(detail::CommandList commands) override {
        auto completion = std::make_shared<detail::Completion>();
        completion->device_id = _device;
        completion->dependencies = commands.waits;
        {
            std::scoped_lock lock{_queue->mutex};
            _queue->work.push_back({std::move(commands), completion});
        }
        _queue->ready.notify_one();
        return completion;
    }
};

class CpuDevice final : public detail::DeviceImpl {
    CpuOptions _options;
    std::shared_ptr<ThreadPool> _pool;
    std::mutex _compile_mutex;

  public:
    explicit CpuDevice(CpuOptions options)
        : _options(std::move(options)), _pool(std::make_shared<ThreadPool>(_options.worker_threads)) {}
    detail::BackendKind kind() const noexcept override { return detail::BackendKind::cpu; }
    std::string name() const override { return "Runes LLVM CPU"; }
    DeviceCapabilities capabilities() const noexcept override {
        DeviceCapabilities result;
#ifdef RUNES_BACKEND_RAYTRACING
        result.ray_tracing = true;
#endif
        return result;
    }
    std::expected<std::shared_ptr<detail::DeviceExtension>, Error> extension(std::string_view name) override {
#ifdef RUNES_BACKEND_RAYTRACING
        if (name == raytracing::detail::RayTracingDeviceImpl::extension_name)
            return create_raytracing_extension(shared_from_this());
#endif
        return detail::DeviceImpl::extension(name);
    }
    std::shared_ptr<detail::BufferState> create_buffer(detail::BufferDesc desc) override {
        auto buffer = std::make_shared<CpuBuffer>(desc.count * desc.element_size);
        detail::initialize_resource(*buffer, desc, shared_from_this());
        return buffer;
    }
    std::shared_ptr<detail::TextureState> create_texture(detail::TextureDesc desc) override {
        auto texture = std::make_shared<CpuTexture>(
            std::size_t(desc.width) * desc.height *
            (desc.format == detail::TextureFormat::rgba32float ? sizeof(float4) : sizeof(float)));
        detail::initialize_resource(*texture, desc, shared_from_this());
        return texture;
    }
    std::shared_ptr<detail::SamplerState> create_sampler(detail::Filter filter, detail::AddressMode u,
                                                         detail::AddressMode v) override {
        auto sampler = std::make_shared<detail::SamplerState>();
        detail::initialize_resource(*sampler, filter, u, v, shared_from_this());
        return sampler;
    }
    std::expected<std::shared_ptr<detail::StreamImpl>, Error> create_stream() override {
        return std::make_shared<CpuStream>(device_id(), _pool);
    }

  protected:
    std::expected<std::shared_ptr<detail::PipelineImpl>, Error>
    compile_impl(std::shared_ptr<const ir::Function> function, CompileOptions options) override {
        return compile_captured_impl(std::move(function), options, {});
    }
    std::expected<std::shared_ptr<detail::PipelineImpl>, Error>
    compile_captured_impl(std::shared_ptr<const ir::Function> function, CompileOptions options,
                          std::span<const ir::CapturedResource> captures) override {
        std::scoped_lock lock{_compile_mutex};
        auto pipeline = std::make_shared<CpuPipeline>();
        std::vector<bool> read(function->parameters.size()), written(function->parameters.size());
        for (const auto &node : function->nodes) {
            if (node.kind == ir::NodeKind::buffer_read || node.kind == ir::NodeKind::buffer_size)
                read.at(node.index) = true;
            if (node.kind == ir::NodeKind::atomic_fetch_add) written.at(node.index) = true;
        }
        for (const auto &block : function->blocks)
            for (const auto &statement : block.statements)
                if (statement.kind == ir::StatementKind::buffer_write) written.at(statement.index) = true;
        for (unsigned i = 0; i < written.size(); ++i)
            if (written[i]) pipeline->written_bindings.push_back(i);
        // Embed only bounded, actually read-only captures. Uniforms stay dynamic,
        // and dispatch checks both updates and aliases with formal outputs.
        std::size_t remaining = 64 * 1024;
        for (const auto &capture : captures) {
            const auto index = capture.parameter_index;
            if (capture.descriptor.kind != ir::ParameterKind::buffer || !read.at(index) || written.at(index)) continue;
            auto resource = std::dynamic_pointer_cast<CpuBuffer>(capture.resource);
            if (!resource || resource->bytes.empty() || resource->bytes.size() > remaining) continue;
            const bool aliased_writer = std::any_of(captures.begin(), captures.end(), [&](const auto &other) {
                return written.at(other.parameter_index) && other.resource == resource;
            });
            if (aliased_writer) continue;
            std::scoped_lock resource_lock{resource->mutex};
            pipeline->frozen.push_back({index, resource->count, resource->element_size, resource->bytes});
            pipeline->frozen_resources.push_back(std::move(resource));
            remaining -= pipeline->frozen.back().bytes.size();
        }
        auto program = internal::compile(*function, options, _options, pipeline->frozen);
        if (!program) return std::unexpected(program.error());
        pipeline->owner = shared_from_this();
        pipeline->device_id = device_id();
        pipeline->backend = kind();
        pipeline->function = std::move(function);
        pipeline->generated_source = program->generated_source;
        pipeline->program = std::move(*program);
        return pipeline;
    }
};
} // namespace
} // namespace runes::cpu::internal

namespace runes::cpu {
std::expected<Device, Error> create_device(CpuOptions options) {
    try {
        return Device{std::make_shared<internal::CpuDevice>(std::move(options))};
    } catch (const std::exception &error) {
        return std::unexpected(Error{.code = ErrorCode::backend_unavailable, .message = error.what()});
    }
}
} // namespace runes::cpu
