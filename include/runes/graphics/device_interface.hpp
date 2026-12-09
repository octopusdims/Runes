#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <future>
#include <memory>
#include <string>
#include <vector>

#include <runes/error.hpp>
#include <runes/compiler.hpp>
#include <runes/graphics/raster_state.hpp>
#include <runes/graphics/render_pass.hpp>
#include <runes/graphics/vertex_attribute.hpp>
#include <runes/graphics/viewport.hpp>
#include <runes/runtime/rhi/resource.hpp>
#include <runes/runtime/rhi/device_extension.hpp>
#include <runes/runtime/rhi/command.hpp>

namespace runes::graphics {

class Device;

struct VertexBufferState {
    std::size_t stride{0};
    std::size_t count{0};
    std::shared_ptr<runes::rhi::BufferState> storage;
};

enum class IndexType : std::uint8_t { u16, u32 };

struct IndexBufferState {
    IndexType type{IndexType::u16};
    std::size_t count{0};
    std::uint32_t max_index{0};
    std::vector<std::byte> bytes;
    std::shared_ptr<runes::rhi::BufferState> storage;
};

struct DepthTargetState {
    std::uint32_t width{0};
    std::uint32_t height{0};
    std::shared_ptr<runes::rhi::TextureState> storage;
};

struct RasterCompileRequest {
    std::shared_ptr<const compiler::PreparedEntry> vertex, fragment;
    VertexLayout layout{0u};
    PipelineDesc descriptor{};
    CompileOptions options{};
};
struct RenderPipelineImpl {
    explicit RenderPipelineImpl(const RasterCompileRequest &request)
        : prepared_vertex{request.vertex}, prepared_fragment{request.fragment},
          vertex{request.vertex->function}, fragment{request.fragment->function},
          layout{request.layout}, descriptor{request.descriptor} {}
    std::shared_ptr<runes::rhi::DeviceImpl> owner;
    DeviceId device_id{0};
    const std::shared_ptr<const compiler::PreparedEntry> prepared_vertex, prepared_fragment;
    const std::shared_ptr<const ir::Function> vertex, fragment;
    VertexLayout layout{0u};
    PipelineDesc descriptor{};
    std::string generated_source;
    virtual ~RenderPipelineImpl() = default;
};

struct DrawCommand {
    std::shared_ptr<RenderPipelineImpl> pipeline;
    std::shared_ptr<VertexBufferState> vertices;
    std::shared_ptr<IndexBufferState> indices;
    std::vector<runes::rhi::ResourceBinding> vertex_resources;
    std::vector<runes::rhi::ResourceBinding> fragment_resources;
    Viewport viewport{};
    ScissorRect scissor{};
    std::uint32_t index_count{0};
    std::uint32_t first_index{0};
    std::uint32_t instance_count{1};
};

struct RenderPassCommand {
    std::shared_ptr<rhi::TextureState> color;
    std::shared_ptr<DepthTargetState> depth;
    RenderPassDesc descriptor{};
    std::vector<DrawCommand> draws;
};

class GraphicsDeviceImpl : public runes::rhi::DeviceExtension {
  public:
    static constexpr std::string_view extension_name = "runes.graphics.raster";
    virtual ~GraphicsDeviceImpl() = default;
    [[nodiscard]] virtual std::string name() const = 0;
    [[nodiscard]] virtual std::shared_ptr<runes::rhi::DeviceImpl> device() const = 0;
    [[nodiscard]] virtual std::expected<std::shared_ptr<RenderPipelineImpl>, Error>
    compile(const RasterCompileRequest &request) = 0;
    [[nodiscard]] virtual std::expected<std::shared_ptr<runes::rhi::ExtensionCommand>, Error>
    encode(RenderPassCommand command) = 0;
};

[[nodiscard]] std::uint64_t pipeline_cache_key(const RasterCompileRequest &request);

[[nodiscard]] std::vector<runes::rhi::ResourceUsage> draw_resource_usages(const DrawCommand &command);
[[nodiscard]] std::vector<rhi::ResourceUsage> render_pass_resource_usages(const RenderPassCommand &command);
[[nodiscard]] std::expected<void, Error> validate_render_pass(const RenderPassCommand &command, DeviceId device);

using compiler::validate_graphics_pipeline;

} // namespace runes::graphics
