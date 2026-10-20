#include "device.hpp"
#include "resource.hpp"
#include "pipeline.hpp"
#include "stream.hpp"
#include "swapchain.hpp"
#include <runes/cpu.hpp>
#ifdef RUNES_BACKEND_RAYTRACING
#include "raytracing.hpp"
#include "embree.hpp"
#endif
namespace runes::cpu::internal {
class Device final : public detail::DeviceImpl {
    CpuOptions _options;
    std::shared_ptr<ThreadPool> _pool;
    std::mutex _compile_mutex;
#ifdef RUNES_BACKEND_RAYTRACING
    std::shared_ptr<EmbreeDevice> _embree{std::make_shared<EmbreeDevice>()};
#endif

  public:
    explicit Device(CpuOptions options)
        : _options(std::move(options)), _pool(std::make_shared<ThreadPool>(_options.worker_threads)) {}
    detail::BackendKind kind() const noexcept override { return detail::BackendKind::cpu; }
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
    std::expected<std::shared_ptr<detail::DeviceExtension>, Error> extension(std::string_view name) override {
#ifdef RUNES_BACKEND_RAYTRACING
        if (name == raytracing::detail::RayTracingDeviceImpl::extension_name)
            return create_raytracing_extension(shared_from_this(), _embree);
#endif
        return detail::DeviceImpl::extension(name);
    }
    std::shared_ptr<detail::BufferState> create_buffer(detail::BufferDesc desc) override {
        auto buffer = std::make_shared<Buffer>(desc.count * desc.element_size);
        detail::initialize_resource(*buffer, desc, shared_from_this());
        return buffer;
    }
    std::shared_ptr<detail::TextureState> create_texture(detail::TextureDesc desc) override {
        auto texture = std::make_shared<Texture>(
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
        return std::make_shared<Stream>(device_id(), _pool);
    }
    std::expected<std::shared_ptr<detail::SwapchainImpl>, Error> create_swapchain(NativeSurface surface,
                                                                                  SwapchainOptions options) override {
        if (!capabilities().presentation) return detail::DeviceImpl::create_swapchain(std::move(surface), options);
        return make_swapchain(shared_from_this(), std::move(surface), options);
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
        return make_pipeline(shared_from_this(), std::move(function), options, _options, captures, _options.vector_width);
    }
};

std::shared_ptr<detail::DeviceImpl> make_device(CpuOptions options) {
    return std::make_shared<Device>(std::move(options));
}

} // namespace runes::cpu::internal
namespace runes::cpu {
std::expected<Device, Error> create_device(CpuOptions options) {
    const auto width = options.vector_width;
    if (width != 0 && width != 1 && width != 4 && width != 8 && width != 16)
        return std::unexpected(Error{.code = ErrorCode::unsupported,
                                     .message = "CPU vector width must be 0, 1, 4, 8 or 16"});
    try {
        return Device{internal::make_device(std::move(options))};
    } catch (const std::exception &error) {
        return std::unexpected(Error{.code = ErrorCode::backend_unavailable, .message = error.what()});
    }
}
} // namespace runes::cpu
