#pragma once
#include <runes/codegen/binding_layout.hpp>

#include <cstddef>
#include <cstdint>
#include <expected>
#include <future>
#include <memory>
#include <string>
#include <vector>

#include <runes/error.hpp>
#include <runes/graphics/raster_state.hpp>
#include <runes/graphics/render_pass.hpp>
#include <runes/graphics/vertex_attribute.hpp>
#include <runes/graphics/viewport.hpp>
#include <runes/runtime/rhi/resource.hpp>
#include <runes/runtime/rhi/device_extension.hpp>
#include <runes/runtime/rhi/command.hpp>

namespace runes::graphics {

class Device;

namespace detail {

struct VertexBufferState {
    std::size_t stride{0};
    std::size_t count{0};
    std::shared_ptr<runes::detail::BufferState> storage;
};

enum class IndexType : std::uint8_t { u16, u32 };

struct IndexBufferState {
    IndexType type{IndexType::u16};
    std::size_t count{0};
    std::uint32_t max_index{0};
    std::vector<std::byte> bytes;
    std::shared_ptr<runes::detail::BufferState> storage;
};

struct DepthTargetState {
    std::uint32_t width{0};
    std::uint32_t height{0};
    std::shared_ptr<runes::detail::TextureState> storage;
};

struct RenderPipelineImpl {
    std::shared_ptr<runes::detail::DeviceImpl> owner;
    DeviceId device_id{0};
    std::shared_ptr<const ir::Function> vertex;
    std::shared_ptr<const ir::Function> fragment;
    VertexLayout layout{0u};
    PipelineDesc descriptor{};
    std::string generated_source;
    codegen::BindingLayout vertex_bindings;
    codegen::BindingLayout fragment_bindings;
    virtual ~RenderPipelineImpl() = default;
};

struct DrawCommand {
    std::shared_ptr<RenderPipelineImpl> pipeline;
    std::shared_ptr<VertexBufferState> vertices;
    std::shared_ptr<IndexBufferState> indices;
    std::vector<runes::detail::ResourceBinding> vertex_resources;
    std::vector<runes::detail::ResourceBinding> fragment_resources;
    std::shared_ptr<runes::detail::TextureState> color;
    std::shared_ptr<DepthTargetState> depth;
    RenderPassDesc pass{};
    Viewport viewport{};
    ScissorRect scissor{};
    std::uint32_t index_count{0};
    std::uint32_t first_index{0};
    std::uint32_t instance_count{1};
    bool first_in_pass{true};
};

class GraphicsDeviceImpl : public runes::detail::DeviceExtension {
public:
    static constexpr std::string_view extension_name = "runes.graphics.raster";
    virtual ~GraphicsDeviceImpl() = default;
    [[nodiscard]] virtual std::string name() const = 0;
    [[nodiscard]] virtual std::shared_ptr<runes::detail::DeviceImpl> device() const = 0;
    [[nodiscard]] virtual std::expected<std::shared_ptr<RenderPipelineImpl>, Error>
    compile(std::shared_ptr<const ir::Function> vertex,
            std::shared_ptr<const ir::Function> fragment,
            VertexLayout layout, PipelineDesc descriptor) = 0;
    [[nodiscard]] virtual std::expected<std::shared_ptr<runes::detail::ExtensionCommand>, Error>
    encode(DrawCommand command) = 0;
};

[[nodiscard]] std::vector<runes::detail::ResourceUsage> draw_resource_usages(const DrawCommand &command);

[[nodiscard]] std::expected<void, Error> validate_graphics_pipeline(
    const ir::Function &vertex, const ir::Function &fragment, const VertexLayout &layout);

struct GraphicsMslArtifact {
    std::string source;
    codegen::BindingLayout vertex_bindings;
    codegen::BindingLayout fragment_bindings;
};

[[nodiscard]] std::expected<GraphicsMslArtifact, Error>
compile_graphics_msl(const ir::Function &vertex, const ir::Function &fragment, const VertexLayout &layout);

[[nodiscard]] std::expected<std::string, Error>
generate_graphics_msl(const ir::Function &vertex,
                      const ir::Function &fragment,
                      const VertexLayout &layout);

} // namespace detail

} // namespace runes::graphics
