#include <chrono>
#include <runes/graphics.hpp>
#include "vulkan_device.hpp"
#include "vulkan_resource.hpp"
#include "vulkan_compiler.hpp"
#include "vulkan_command_encoder.hpp"
#include <sstream>

namespace runes::vulkan::detail {
namespace {
struct VulkanRenderPipeline final : graphics::RenderPipelineImpl {
    std::shared_ptr<NativeRasterPipeline> native;
};
class VulkanRenderPassCommand final : public runes::rhi::ExtensionCommand {
    graphics::RenderPassCommand _pass;

  public:
    explicit VulkanRenderPassCommand(graphics::RenderPassCommand pass) : _pass{std::move(pass)} {}
    std::vector<runes::rhi::ResourceUsage> resource_usages() const override {
        return graphics::render_pass_resource_usages(_pass);
    }
    std::expected<void, Error> validate(DeviceId device) const override {
        return graphics::validate_render_pass(_pass, device);
    }
    std::expected<void, Error> encode(const runes::rhi::NativeCommandContext &context) const override {
        if (context.backend != runes::rhi::BackendKind::vulkan || !context.backend_context)
            return std::unexpected(error("Vulkan raster requires a Vulkan stream", ErrorCode::unsupported));
        try {
            auto &e = *static_cast<VulkanCommandEncoder *>(context.backend_context);
            auto &n = e.native();
            struct PreparedDraw {
                std::shared_ptr<VulkanRenderPipeline> pipeline;
                std::array<VkDescriptorSet, 2> sets;
            };
            std::vector<PreparedDraw> prepared;
            prepared.reserve(_pass.draws.size());
            // All transitions and descriptor preparation precede the render scope.
            for (const auto &draw : _pass.draws) {
                auto pipeline = std::dynamic_pointer_cast<VulkanRenderPipeline>(draw.pipeline);
                if (!pipeline) return std::unexpected(error("foreign native raster pipeline", ErrorCode::invalid_binding));
                prepared.push_back({pipeline, {
                    e.bind(*pipeline->native->vertex, draw.vertex_resources, {}, draw.vertices->storage),
                    e.bind(*pipeline->native->fragment, draw.fragment_resources)}});
                e.buffer(dynamic_cast<VulkanBuffer &>(*draw.indices->storage),
                         VK_PIPELINE_STAGE_2_INDEX_INPUT_BIT, VK_ACCESS_2_INDEX_READ_BIT);
            }
            auto &color = dynamic_cast<VulkanTexture &>(*_pass.color);
            e.texture(color, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                      VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                      VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
            VkRenderingAttachmentInfo attachment{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
            attachment.imageView = color.view;
            attachment.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            attachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            attachment.loadOp =
                _pass.descriptor.clear ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD;
            for (int k = 0; k < 4; ++k)
                attachment.clearValue.color.float32[k] = _pass.descriptor.clear_color[k];
            VkRenderingAttachmentInfo depth{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
            if (_pass.depth) {
                auto &t = dynamic_cast<VulkanTexture &>(*_pass.depth->storage);
                e.texture(t, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
                          VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
                              VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
                          VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                              VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT);
                depth.imageView = t.view;
                depth.imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
                depth.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
                depth.loadOp = attachment.loadOp;
                depth.clearValue.depthStencil.depth = _pass.descriptor.clear_depth;
            }
            VkRenderingInfo render{VK_STRUCTURE_TYPE_RENDERING_INFO};
            render.renderArea.extent = {color.width, color.height};
            render.layerCount = 1;
            render.colorAttachmentCount = 1;
            render.pColorAttachments = &attachment;
            if (_pass.depth)
                render.pDepthAttachment = &depth;
            e.flush();
            n.vk.vkCmdBeginRendering(e.cb(), &render);
            for (std::size_t i = 0; i < _pass.draws.size(); ++i) {
                const auto &d = _pass.draws[i];
                const auto &p = prepared[i].pipeline;
                const auto &sets = prepared[i].sets;
                const auto &indices = dynamic_cast<VulkanBuffer &>(*d.indices->storage);
                const auto pipeline = _pass.depth && p->native->pipeline_with_depth ? p->native->pipeline_with_depth
                                                                                : p->native->pipeline;
                n.vk.vkCmdBindPipeline(e.cb(), VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
                n.vk.vkCmdBindDescriptorSets(e.cb(), VK_PIPELINE_BIND_POINT_GRAPHICS, p->native->layout, 0, 2,
                                             sets.data(), 0, nullptr);
                VkViewport viewport{static_cast<float>(d.viewport.x),
                                    static_cast<float>(d.viewport.y + d.viewport.height),
                                    static_cast<float>(d.viewport.width),
                                    -static_cast<float>(d.viewport.height),
                                    static_cast<float>(d.viewport.near_depth),
                                    static_cast<float>(d.viewport.far_depth)};
                VkRect2D scissor{{static_cast<std::int32_t>(d.scissor.x), static_cast<std::int32_t>(d.scissor.y)},
                                 {d.scissor.width, d.scissor.height}};
                n.vk.vkCmdSetViewport(e.cb(), 0, 1, &viewport);
                n.vk.vkCmdSetScissor(e.cb(), 0, 1, &scissor);
                n.vk.vkCmdBindIndexBuffer(e.cb(), indices.buffer, 0,
                                          d.indices->type == graphics::IndexType::u16 ? VK_INDEX_TYPE_UINT16
                                                                                      : VK_INDEX_TYPE_UINT32);
                n.vk.vkCmdDrawIndexed(e.cb(), d.index_count, d.instance_count, d.first_index, 0, 0);
            }
            n.vk.vkCmdEndRendering(e.cb());
            return {};
        } catch (const Failure &f) {
            return std::unexpected(f.error);
        }
    }
};
class VulkanGraphicsDevice final : public graphics::GraphicsDeviceImpl {
    std::shared_ptr<VulkanDevice> _device;
    std::mutex _mutex;
    std::map<std::uint64_t, std::weak_ptr<VulkanRenderPipeline>> _cache;

  public:
    explicit VulkanGraphicsDevice(std::shared_ptr<VulkanDevice> d) : _device{std::move(d)} {}
    std::string name() const override { return _device->name(); }
    std::shared_ptr<runes::rhi::DeviceImpl> device() const override { return _device; }
    std::expected<std::shared_ptr<runes::rhi::ExtensionCommand>, Error> encode(graphics::RenderPassCommand d) override {
        return std::make_shared<VulkanRenderPassCommand>(std::move(d));
    }
    std::expected<std::shared_ptr<graphics::RenderPipelineImpl>, Error>
    compile(const graphics::RasterCompileRequest &request) override {
        auto vertex = request.vertex->function, fragment = request.fragment->function;
        auto layout = request.layout;
        auto descriptor = request.descriptor;
        auto *diagnostics = request.options.diagnostics;
        if (diagnostics) diagnostics->backend_cache_lookup = true;
        if (auto valid = graphics::validate_graphics_pipeline(*vertex, *fragment, layout); !valid)
            return std::unexpected(valid.error());
        const auto key = graphics::pipeline_cache_key(request);
        std::scoped_lock lock{_mutex};
        if (auto it = _cache.find(key); it != _cache.end())
            if (auto p = it->second.lock()) {
                if (diagnostics) diagnostics->backend_cache_hit = true;
                return p;
            }
        codegen::SpirvOptions options;
        options.immutable_locals = request.options.spirv_immutable_locals;
        options.fast_math = request.options.fast_math;
        options.vertex_stride = layout.stride();
        for (auto &a : layout.attributes())
            options.attributes.push_back({a.location, a.type, a.offset});
        std::map<unsigned, runes::Type> varying_types;
        for (auto &block : vertex->blocks)
            for (auto &s : block.statements)
                if (s.kind == ir::StatementKind::set_varying)
                    varying_types[s.index] = vertex->node(s.operands[0]).type;
        unsigned location = 0;
        for (auto [logical, type] : varying_types) {
            options.varyings.push_back({logical, location, type});
            location += type.columns;
        }
        const auto codegen_begin = std::chrono::steady_clock::now();
        auto va = codegen::compile_spirv(*vertex, options), fa = codegen::compile_spirv(*fragment, options);
        if (diagnostics) diagnostics->graphics_codegen_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - codegen_begin).count();
        if (!va)
            return std::unexpected(va.error());
        if (!fa)
            return std::unexpected(fa.error());
        auto diagnostic_source = va->assembly + "\n; Fragment stage\n" + fa->assembly;
        try {
            auto p = std::make_shared<VulkanRenderPipeline>();
            p->owner = _device;
            p->device_id = _device->device_id();
            p->vertex = std::move(vertex);
            p->fragment = std::move(fragment);
            p->layout = std::move(layout);
            p->descriptor = descriptor;
            p->generated_source = diagnostic_source;
            RasterOptions state;
            state.cull = descriptor.cull == graphics::CullMode::none    ? VK_CULL_MODE_NONE
                         : descriptor.cull == graphics::CullMode::front ? VK_CULL_MODE_FRONT_BIT
                                                                        : VK_CULL_MODE_BACK_BIT;
            state.front = descriptor.front_face == graphics::FrontFace::counter_clockwise
                              ? VK_FRONT_FACE_COUNTER_CLOCKWISE
                              : VK_FRONT_FACE_CLOCKWISE;
            state.blend = descriptor.blend.enabled;
            state.depth = descriptor.depth.enabled;
            state.depth_write = descriptor.depth.write_enabled;
            state.allow_depth_attachment = true;
            state.compare = descriptor.depth.compare == graphics::CompareFunction::always ? VK_COMPARE_OP_ALWAYS
                            : descriptor.depth.compare == graphics::CompareFunction::less ? VK_COMPARE_OP_LESS
                                                                                          : VK_COMPARE_OP_LESS_OR_EQUAL;
            const auto native_begin = std::chrono::steady_clock::now();
            p->native = create_raster_pipeline(_device->native, std::move(*va), std::move(*fa), state);
            if (diagnostics) diagnostics->native_pipeline_creation_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - native_begin).count();
            _cache[key] = p;
            return p;
        } catch (const Failure &e) {
            auto diagnostic = e.error;
            diagnostic.generated_source = std::move(diagnostic_source);
            return std::unexpected(diagnostic);
        }
    }
};
} // namespace
std::expected<std::shared_ptr<runes::rhi::DeviceExtension>, Error>
create_vulkan_raster_extension(const std::shared_ptr<runes::rhi::DeviceImpl> &device) {
    auto implementation = std::dynamic_pointer_cast<VulkanDevice>(device);
    if (!implementation) return std::unexpected(error("device has no Vulkan raster extension", ErrorCode::unsupported));
    return std::make_shared<VulkanGraphicsDevice>(std::move(implementation));
}
} // namespace runes::vulkan::detail
