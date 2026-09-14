#include <runes/graphics.hpp>
#include <iostream>

using namespace runes;
namespace {
struct RasterExtension final : graphics::detail::GraphicsDeviceImpl {
    std::shared_ptr<detail::DeviceImpl> owner;
    explicit RasterExtension(std::shared_ptr<detail::DeviceImpl> device) : owner{std::move(device)} {}
    std::string name() const override { return "custom raster extension"; }
    std::shared_ptr<detail::DeviceImpl> device() const override { return owner; }
    std::expected<std::shared_ptr<graphics::detail::RenderPipelineImpl>, Error>
    compile(std::shared_ptr<const ir::Function>, std::shared_ptr<const ir::Function>,
            graphics::VertexLayout, graphics::PipelineDesc) override { return nullptr; }
    std::expected<std::shared_ptr<detail::ExtensionCommand>, Error>
    encode(graphics::detail::DrawCommand) override { return nullptr; }
};
struct CustomDevice final : detail::DeviceImpl {
    detail::BackendKind kind() const noexcept override { return detail::BackendKind::custom; }
    std::string name() const override { return "custom backend"; }
    DeviceCapabilities capabilities() const noexcept override { return {.native_graphics = true}; }
    std::shared_ptr<detail::BufferState> create_buffer(detail::BufferDesc) override { return {}; }
    std::shared_ptr<detail::TextureState> create_texture(detail::TextureDesc) override { return {}; }
    std::shared_ptr<detail::SamplerState>
    create_sampler(detail::Filter, detail::AddressMode, detail::AddressMode) override { return {}; }
    std::expected<std::shared_ptr<detail::StreamImpl>, Error> create_stream() override { return nullptr; }
    std::expected<std::shared_ptr<detail::PipelineImpl>, Error>
    compile_impl(std::shared_ptr<const ir::Function>, CompileOptions) override { return nullptr; }
    std::expected<std::shared_ptr<detail::DeviceExtension>, Error> extension(std::string_view name) override {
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
    std::weak_ptr<detail::DeviceImpl> released;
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
