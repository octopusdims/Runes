#include <runes/graphics.hpp>
#include <iostream>

using namespace runes;
namespace {
struct RasterExtension final : graphics::GraphicsDeviceImpl {
    std::shared_ptr<rhi::DeviceImpl> owner;
    explicit RasterExtension(std::shared_ptr<rhi::DeviceImpl> device) : owner{std::move(device)} {}
    std::string name() const override { return "custom raster extension"; }
    std::shared_ptr<rhi::DeviceImpl> device() const override { return owner; }
    std::expected<std::shared_ptr<graphics::RenderPipelineImpl>, Error> compile(std::shared_ptr<const ir::Function>,
                                                                                std::shared_ptr<const ir::Function>,
                                                                                graphics::VertexLayout,
                                                                                graphics::PipelineDesc) override {
        return nullptr;
    }
    std::expected<std::shared_ptr<rhi::ExtensionCommand>, Error> encode(graphics::DrawCommand) override {
        return nullptr;
    }
};
struct CustomDevice final : rhi::DeviceImpl {
    rhi::BackendKind kind() const noexcept override { return rhi::BackendKind::custom; }
    std::string name() const override { return "custom backend"; }
    DeviceCapabilities capabilities() const noexcept override { return {.native_graphics = true}; }
    std::shared_ptr<rhi::BufferState> create_buffer(rhi::BufferDesc) override { return {}; }
    std::shared_ptr<rhi::TextureState> create_texture(rhi::TextureDesc) override { return {}; }
    std::shared_ptr<rhi::SamplerState> create_sampler(rhi::Filter, rhi::AddressMode, rhi::AddressMode) override {
        return {};
    }
    std::expected<std::shared_ptr<rhi::StreamImpl>, Error> create_stream() override { return nullptr; }
    std::expected<std::shared_ptr<rhi::PipelineImpl>, Error> compile_impl(std::shared_ptr<const ir::Function>,
                                                                          CompileOptions) override {
        return nullptr;
    }
    std::expected<std::shared_ptr<rhi::DeviceExtension>, Error> extension(std::string_view name) override {
        if (name == RasterExtension::extension_name) {
            return std::make_shared<RasterExtension>(shared_from_this());
        }
        return DeviceImpl::extension(name);
    }
};
} // namespace

int main() {
    Context context;
    if (!context.register_backend("custom", []() -> std::expected<Device, Error> {
            return Device{std::make_shared<CustomDevice>()};
        })) { return 1; }
    std::weak_ptr<rhi::DeviceImpl> released;
    {
        auto device = context.create_device("custom");
        if (!device || device->implementation()->extension("missing")) { return 2; }
        released = device->implementation();
        auto graphics = graphics::create_device(*device);
        if (!graphics || graphics->compute_device().id() != device->id()) { return 3; }
        *device = Device{};
        if (released.expired() || graphics->name() != "custom raster extension") { return 4; }
    }
    if (!released.expired()) { return 5; }
    std::cout << "Custom raster discovery and extension ownership passed\n";
}
