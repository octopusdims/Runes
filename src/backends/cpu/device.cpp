#include "device.hpp"
#include "resource.hpp"
#include "pipeline.hpp"
#include "stream.hpp"
#include "swapchain.hpp"
#include <runes/backends/cpu.hpp>
#ifdef RUNES_BACKEND_RAYTRACING
#include "raytracing.hpp"
#include "embree.hpp"
#endif
namespace runes::cpu::detail {
ProgramCache::ProgramCache(const CpuOptions &options)
    : disk(std::make_shared<runes::detail::ShaderDiskCache>(
          options.shader_cache.with_fallback(options.cache_directory), ".objcache")) {}
namespace {
class Device final : public rhi::DeviceImpl {
    CpuOptions _options;
    unsigned _vector_width;
    std::shared_ptr<ThreadPool> _pool;
    ProgramCache _programs;
#ifdef RUNES_BACKEND_RAYTRACING
    std::shared_ptr<EmbreeDevice> _embree{std::make_shared<EmbreeDevice>()};
#endif

  public:
    explicit Device(CpuOptions options, unsigned vector_width)
        : _options(std::move(options)), _vector_width(vector_width),
          _pool(std::make_shared<ThreadPool>(_options.worker_threads)), _programs(_options) {}
    runes::detail::ShaderDiskCache *shader_disk_cache() noexcept override {
        return _programs.disk->enabled() ? _programs.disk.get() : nullptr;
    }
    rhi::BackendKind kind() const noexcept override { return rhi::BackendKind::cpu; }
    std::string name() const override { return "Runes LLVM CPU"; }
    DeviceCapabilities capabilities() const noexcept override {
        DeviceCapabilities result;
#if defined(_WIN32) || (defined(__unix__) && !defined(__APPLE__))
        result.presentation = true;
#endif
#ifdef RUNES_BACKEND_RAYTRACING
        result.ray_tracing = true;
#endif
        return result;
    }
    std::expected<std::shared_ptr<rhi::DeviceExtension>, Error> extension(std::string_view name) override {
#ifdef RUNES_BACKEND_RAYTRACING
        if (name == raytracing::RayTracingDeviceImpl::extension_name)
            return create_raytracing_extension(shared_from_this(), _embree);
#endif
        return rhi::DeviceImpl::extension(name);
    }
    std::shared_ptr<rhi::BufferState> create_buffer(rhi::BufferDesc desc) override {
        auto buffer = std::make_shared<Buffer>(desc.count * desc.element_size);
        rhi::initialize_resource(*buffer, desc, shared_from_this());
        return buffer;
    }
    std::shared_ptr<rhi::TextureState> create_texture(rhi::TextureDesc desc) override {
        auto texture = std::make_shared<Texture>(desc.storage_bytes());
        rhi::initialize_resource(*texture, desc, shared_from_this());
        return texture;
    }
    std::shared_ptr<rhi::SamplerState> create_sampler(rhi::Filter filter, rhi::AddressMode u,
                                                      rhi::AddressMode v) override {
        auto sampler = std::make_shared<rhi::SamplerState>();
        rhi::initialize_resource(*sampler, filter, u, v, shared_from_this());
        return sampler;
    }
    std::shared_ptr<rhi::SamplerState> create_mip_sampler(rhi::Filter filter, rhi::AddressMode u,
                                                         rhi::AddressMode v, rhi::Filter mip) override {
        auto state = create_sampler(filter, u, v);
        state->mip_filter = mip;
        return state;
    }
    std::expected<std::shared_ptr<rhi::StreamImpl>, Error> create_stream() override {
        return std::make_shared<Stream>(device_id(), _pool);
    }
    std::expected<std::shared_ptr<rhi::SwapchainImpl>, Error> create_swapchain(NativeSurface surface,
                                                                               SwapchainOptions options) override {
        if (!capabilities().presentation) return rhi::DeviceImpl::create_swapchain(std::move(surface), options);
        return make_swapchain(shared_from_this(), std::move(surface), options);
    }

  protected:
    std::expected<std::shared_ptr<rhi::PipelineImpl>, Error> compile_impl(const rhi::ComputeCompileRequest &request) override {
        return make_pipeline(shared_from_this(), request, _options, _vector_width, _programs);
    }
};
} // namespace

std::shared_ptr<rhi::DeviceImpl> make_device(CpuOptions options, unsigned vector_width) {
    return std::make_shared<Device>(std::move(options), vector_width);
}

} // namespace runes::cpu::detail
namespace runes::cpu {
std::expected<Device, Error> create_device(CpuOptions options) {
    try {
        return Device{detail::make_device(std::move(options))};
    } catch (const std::exception &error) {
        return std::unexpected(Error{.code = ErrorCode::backend_unavailable, .message = error.what()});
    }
}
} // namespace runes::cpu
