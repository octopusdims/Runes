#pragma once

#include "metal_compiler.hpp"
#include <runes/runtime/rhi/device_interface.hpp>

namespace runes::metal::detail {

#ifdef RUNES_ENABLE_NATIVE_INTEROP
struct MetalInteropRegistry;
#endif

class MetalDevice final : public rhi::DeviceImpl {
    __strong id<MTLDevice> _device;
    MetalCompiler _compiler;
    bool _owns_capture{};
#ifdef RUNES_ENABLE_NATIVE_INTEROP
    // Lazily allocated, weak-resource bookkeeping only; no owner cycle.
    std::mutex _interop_mutex;
    std::shared_ptr<MetalInteropRegistry> _interop_registry;
#endif

  public:
    explicit MetalDevice(id<MTLDevice> device, ShaderCacheOptions cache = {})
        : _device{device}, _compiler{std::move(cache)} {}
    ~MetalDevice() override;
    void start_profile_capture();
    runes::detail::ShaderDiskCache *shader_disk_cache() noexcept override { return _compiler.disk_cache(); }
    rhi::BackendKind kind() const noexcept override { return rhi::BackendKind::metal; }
    std::string name() const override;
    void *native_handle() const noexcept override { return (__bridge void *)_device; }
    DeviceCapabilities capabilities() const noexcept override;
    [[nodiscard]] bool supports_ray_queries() const noexcept;
    [[nodiscard]] std::expected<std::shared_ptr<rhi::PipelineImpl>, Error>
    compile_alias_variant(const rhi::ComputeCompileRequest &request, bool force_argument_buffer) {
        return _compiler.compile(shared_from_this(), _device, request, force_argument_buffer);
    }
#ifdef RUNES_ENABLE_NATIVE_INTEROP
    [[nodiscard]] std::shared_ptr<MetalInteropRegistry> interop_registry();
#endif
    std::expected<std::shared_ptr<rhi::DeviceExtension>, Error> extension(std::string_view name) override;
    std::shared_ptr<rhi::BufferState> create_buffer(rhi::BufferDesc desc) override;
    std::shared_ptr<rhi::TextureState> create_texture(rhi::TextureDesc desc) override;
    std::shared_ptr<rhi::SamplerState> create_sampler(rhi::Filter filter, rhi::AddressMode u,
                                                      rhi::AddressMode v) override;
    std::shared_ptr<rhi::SamplerState> create_mip_sampler(rhi::Filter f, rhi::AddressMode u, rhi::AddressMode v,
                                                         rhi::Filter mip) override;
    std::expected<std::shared_ptr<rhi::StreamImpl>, Error> create_stream() override;
    std::expected<std::shared_ptr<rhi::Completion>, Error> create_completion_source() override;
    std::expected<std::shared_ptr<rhi::SwapchainImpl>, Error> create_swapchain(NativeSurface surface,
                                                                               SwapchainOptions options) override;

  protected:
    std::expected<std::shared_ptr<rhi::PipelineImpl>, Error> compile_impl(const rhi::ComputeCompileRequest &request) override {
        return _compiler.compile(shared_from_this(), _device, request);
    }
};

} // namespace runes::metal::detail
