#pragma once

#include <expected>
#include <future>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include <runes/error.hpp>
#include <runes/runtime/capture_binding.hpp>
#include <runes/runtime/rhi/command.hpp>
#include <runes/runtime/rhi/device_extension.hpp>
#include <runes/runtime/rhi/stream_interface.hpp>
#include <runes/runtime/rhi/swapchain_interface.hpp>

namespace runes {
class Device;
class Kernel;
namespace detail { class ShaderDiskCache; }
namespace dsl { struct Function; }
namespace ir { struct EntryLayout; }
}

namespace runes::rhi {

class DeviceImpl : public std::enable_shared_from_this<DeviceImpl> {
    friend class runes::Device;
    struct PreparationCache;
    std::unique_ptr<PreparationCache> _preparations;
    DeviceId _id;
    std::mutex _stream_mutex;
    std::shared_ptr<StreamImpl> _default_stream;

    // Typed DSL calls resolve the bindings without constructing a second
    // inspectable Kernel. Dynamic kernels already own that same layout.
    struct BoundPipeline {
        std::shared_ptr<PipelineImpl> pipeline;
        std::vector<CaptureBinding> captures;
    };
    std::expected<BoundPipeline, Error> compile_recording(const dsl::Function &, CompileOptions);
    std::expected<std::shared_ptr<PipelineImpl>, Error> compile_resolved(
        const dsl::Function &, const ir::EntryLayout *, std::span<const CaptureBinding>, std::size_t, CompileOptions);
    std::expected<std::shared_ptr<PipelineImpl>, Error> lower(const ComputeCompileRequest &);

  public:
    DeviceImpl();
    virtual ~DeviceImpl();
    // Intermediate compute artifacts share the backend's private directory and
    // byte budget. Backends without persistence keep the default.
    [[nodiscard]] virtual runes::detail::ShaderDiskCache *shader_disk_cache() noexcept { return nullptr; }
    [[nodiscard]] DeviceId device_id() const noexcept { return _id; }
    [[nodiscard]] virtual BackendKind kind() const noexcept = 0;
    [[nodiscard]] virtual std::string name() const = 0;
    [[nodiscard]] virtual DeviceCapabilities capabilities() const noexcept = 0;
    [[nodiscard]] virtual void *native_handle() const noexcept { return nullptr; }
    [[nodiscard]] virtual std::expected<std::shared_ptr<DeviceExtension>, Error> extension(std::string_view name) {
        return std::unexpected(
            Error{.code = ErrorCode::unsupported, .message = "device extension is unavailable: " + std::string{name}});
    }
    [[nodiscard]] virtual std::shared_ptr<BufferState> create_buffer(BufferDesc descriptor) = 0;
    [[nodiscard]] virtual std::shared_ptr<TextureState> create_texture(TextureDesc descriptor) = 0;
    [[nodiscard]] virtual std::shared_ptr<SamplerState> create_sampler(Filter filter, AddressMode u, AddressMode v) = 0;
    [[nodiscard]] virtual std::shared_ptr<SamplerState> create_mip_sampler(Filter f, AddressMode u, AddressMode v, Filter mip) {
        if (mip != Filter::nearest) throw std::invalid_argument{"backend does not support linear mip filtering"};
        return create_sampler(f, u, v);
    }
    [[nodiscard]] virtual std::expected<std::shared_ptr<StreamImpl>, Error> create_stream() = 0;
    [[nodiscard]] virtual std::expected<std::shared_ptr<Completion>, Error> create_completion_source() {
        auto completion = std::make_shared<Completion>();
        completion->device_id = device_id();
        return completion;
    }
    [[nodiscard]] std::expected<std::shared_ptr<StreamImpl>, Error> default_stream();
    [[nodiscard]] virtual std::expected<std::shared_ptr<SwapchainImpl>, Error>
    create_swapchain(NativeSurface surface, SwapchainOptions options);
    [[nodiscard]] std::expected<std::shared_ptr<PipelineImpl>, Error>
    compile(std::shared_ptr<const ir::Function> function, CompileOptions options,
            std::span<const CaptureBinding> captures = {});
    [[nodiscard]] std::expected<std::shared_ptr<PipelineImpl>, Error> compile(const Kernel &kernel,
                                                                              CompileOptions options);

  protected:
    // Receives a non-null, validated compute entry before any backend cache lookup.
    [[nodiscard]] virtual std::expected<std::shared_ptr<PipelineImpl>, Error>
    compile_impl(const ComputeCompileRequest &request) = 0;
};

} // namespace runes::rhi
