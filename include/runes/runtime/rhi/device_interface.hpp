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
class RecordedKernel;
}

namespace runes::detail {

class DeviceImpl : public std::enable_shared_from_this<DeviceImpl> {
    DeviceId _id;
    std::mutex _stream_mutex;
    std::shared_ptr<StreamImpl> _default_stream;

  public:
    DeviceImpl();
    virtual ~DeviceImpl() = default;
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
    [[nodiscard]] std::expected<std::shared_ptr<PipelineImpl>, Error> compile(const RecordedKernel &kernel,
                                                                              CompileOptions options);

  private:
    [[nodiscard]] std::expected<std::shared_ptr<PipelineImpl>, Error>
    prepare(std::shared_ptr<const ir::Function> function, CompileOptions options,
            std::span<const CaptureBinding> captures, const RecordedKernel *recording);

  protected:
    // Receives a non-null, validated compute entry before any backend cache lookup.
    [[nodiscard]] virtual std::expected<std::shared_ptr<PipelineImpl>, Error>
    compile_impl(std::shared_ptr<const ir::Function> function, CompileOptions options) = 0;
    [[nodiscard]] virtual std::expected<std::shared_ptr<PipelineImpl>, Error>
    compile_captured_impl(std::shared_ptr<const ir::Function> function, CompileOptions options,
                          std::span<const CaptureBinding>) {
        return compile_impl(std::move(function), options);
    }
};

[[nodiscard]] std::expected<std::shared_ptr<Completion>, Error>
submit_commands(const std::shared_ptr<DeviceImpl> &device, const std::shared_ptr<StreamImpl> &stream,
                CommandList commands);

} // namespace runes::detail
