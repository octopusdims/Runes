#include <runes/graphics.hpp>
#include "vulkan_common.hpp"
#include <sstream>

namespace runes::graphics {
namespace {
namespace vk = runes::vulkan;
struct VulkanRenderPipeline final : detail::RenderPipelineImpl {
    std::shared_ptr<vk::NativeRasterPipeline> native;
};
class VulkanDrawCommand final : public runes::detail::ExtensionCommand {
    detail::DrawCommand _draw;

  public:
    explicit VulkanDrawCommand(detail::DrawCommand d) : _draw{std::move(d)} {}
    std::vector<runes::detail::ResourceUsage> resource_usages() const override {
        return detail::draw_resource_usages(_draw);
    }
    std::expected<void, Error> validate(DeviceId device) const override {
        if (!_draw.pipeline || _draw.pipeline->device_id != device)
            return std::unexpected(vk::error("foreign raster pipeline", ErrorCode::invalid_binding));
        for (auto &u : resource_usages())
            if (!u.resource || u.resource->device_id != device)
                return std::unexpected(vk::error("foreign raster resource", ErrorCode::invalid_binding));
        return {};
    }
    std::expected<void, Error> encode(const runes::detail::NativeCommandContext &context) const override {
        if (context.backend != runes::detail::BackendKind::vulkan || !context.backend_context)
            return std::unexpected(
                vk::error("Vulkan raster requires a Vulkan stream", ErrorCode::unsupported));
        try {
            auto &e = *static_cast<vk::VulkanCommandEncoder *>(context.backend_context);
            auto &n = e.native();
            auto &d = _draw;
            auto p = std::dynamic_pointer_cast<VulkanRenderPipeline>(d.pipeline);
            if (!p)
                return std::unexpected(
                    vk::error("foreign native raster pipeline", ErrorCode::invalid_binding));
            VkDescriptorSet sets[]{e.bind(*p->native->vertex, d.vertex_resources, {}, d.vertices->storage),
                                   e.bind(*p->native->fragment, d.fragment_resources)};
            auto &indices = dynamic_cast<vk::VulkanBuffer &>(*d.indices->storage);
            e.buffer(indices, VK_PIPELINE_STAGE_2_INDEX_INPUT_BIT, VK_ACCESS_2_INDEX_READ_BIT);
            auto &color = dynamic_cast<vk::VulkanTexture &>(*d.color);
            e.texture(color, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                      VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                      VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
            VkRenderingAttachmentInfo attachment{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
            attachment.imageView = color.view;
            attachment.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            attachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            attachment.loadOp =
                d.first_in_pass && d.pass.clear ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD;
            for (int k = 0; k < 4; ++k)
                attachment.clearValue.color.float32[k] = d.pass.clear_color[k];
            VkRenderingAttachmentInfo depth{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
            if (d.depth) {
                auto &t = dynamic_cast<vk::VulkanTexture &>(*d.depth->storage);
                e.texture(t, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
                          VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
                              VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
                          VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                              VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT);
                depth.imageView = t.view;
                depth.imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
                depth.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
                depth.loadOp = attachment.loadOp;
                depth.clearValue.depthStencil.depth = d.pass.clear_depth;
            }
            VkRenderingInfo render{VK_STRUCTURE_TYPE_RENDERING_INFO};
            render.renderArea.extent = {color.width, color.height};
            render.layerCount = 1;
            render.colorAttachmentCount = 1;
            render.pColorAttachments = &attachment;
            if (d.depth)
                render.pDepthAttachment = &depth;
            e.flush();
            n.vk.vkCmdBeginRendering(e.cb(), &render);
            const auto pipeline = d.depth && p->native->pipeline_with_depth ? p->native->pipeline_with_depth
                                                                            : p->native->pipeline;
            n.vk.vkCmdBindPipeline(e.cb(), VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
            n.vk.vkCmdBindDescriptorSets(e.cb(), VK_PIPELINE_BIND_POINT_GRAPHICS, p->native->layout, 0, 2,
                                         sets, 0, nullptr);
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
                                      d.indices->type == detail::IndexType::u16 ? VK_INDEX_TYPE_UINT16
                                                                                : VK_INDEX_TYPE_UINT32);
            n.vk.vkCmdDrawIndexed(e.cb(), d.index_count, d.instance_count, d.first_index, 0, 0);
            n.vk.vkCmdEndRendering(e.cb());
            return {};
        } catch (const vk::Failure &f) {
            return std::unexpected(f.error);
        }
    }
};
class VulkanGraphicsDevice final : public detail::GraphicsDeviceImpl {
    std::shared_ptr<vk::VulkanDevice> _device;
    std::mutex _mutex;
    std::map<std::string, std::weak_ptr<VulkanRenderPipeline>> _cache;

  public:
    explicit VulkanGraphicsDevice(std::shared_ptr<vk::VulkanDevice> d) : _device{std::move(d)} {}
    std::string name() const override { return _device->name(); }
    std::shared_ptr<runes::detail::DeviceImpl> device() const override { return _device; }
    std::expected<std::shared_ptr<runes::detail::ExtensionCommand>, Error>
    encode(detail::DrawCommand d) override {
        return std::make_shared<VulkanDrawCommand>(std::move(d));
    }
    std::expected<std::shared_ptr<detail::RenderPipelineImpl>, Error>
    compile(std::shared_ptr<const ir::Function> vertex, std::shared_ptr<const ir::Function> fragment,
            VertexLayout layout, PipelineDesc descriptor) override {
        if (auto valid = detail::validate_graphics_pipeline(*vertex, *fragment, layout); !valid)
            return std::unexpected(valid.error());
        std::ostringstream key;
        key << ir::preparation_cache_hash(*vertex, descriptor.optimize_ir, false) << ':'
            << ir::preparation_cache_hash(*fragment, descriptor.optimize_ir, false) << ':' << layout.stride() << ':'
            << int(descriptor.cull) << ':' << int(descriptor.front_face) << ':' << descriptor.blend.enabled
            << ':' << descriptor.depth.enabled << ':' << descriptor.depth.write_enabled << ':'
            << int(descriptor.depth.compare) << ':' << descriptor.spirv_immutable_locals;
        for (auto &a : layout.attributes())
            key << ':' << a.location << ':' << a.type.to_string() << ':' << a.offset;
        std::scoped_lock lock{_mutex};
        if (auto it = _cache.find(key.str()); it != _cache.end())
            if (auto p = it->second.lock())
                return p;
        codegen::SpirvOptions options;
        options.immutable_locals = descriptor.spirv_immutable_locals;
        options.vertex_stride = layout.stride();
        for (auto &a : layout.attributes())
            options.attributes.push_back({a.location, a.type, a.offset});
        std::map<unsigned, ir::Type> varying_types;
        for (auto &block : vertex->blocks)
            for (auto &s : block.statements)
                if (s.kind == ir::StatementKind::set_varying)
                    varying_types[s.index] = vertex->node(s.operands[0]).type;
        unsigned location = 0;
        for (auto [logical, type] : varying_types) {
            options.varyings.push_back({logical, location, type});
            location += type.columns;
        }
        auto va = codegen::compile_spirv(*vertex, options), fa = codegen::compile_spirv(*fragment, options);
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
            vk::RasterOptions state;
            state.cull = descriptor.cull == CullMode::none    ? VK_CULL_MODE_NONE
                         : descriptor.cull == CullMode::front ? VK_CULL_MODE_FRONT_BIT
                                                              : VK_CULL_MODE_BACK_BIT;
            state.front = descriptor.front_face == FrontFace::counter_clockwise
                              ? VK_FRONT_FACE_COUNTER_CLOCKWISE
                              : VK_FRONT_FACE_CLOCKWISE;
            state.blend = descriptor.blend.enabled;
            state.depth = descriptor.depth.enabled;
            state.depth_write = descriptor.depth.write_enabled;
            state.allow_depth_attachment = true;
            state.compare = descriptor.depth.compare == CompareFunction::always ? VK_COMPARE_OP_ALWAYS
                            : descriptor.depth.compare == CompareFunction::less ? VK_COMPARE_OP_LESS
                                                                                : VK_COMPARE_OP_LESS_OR_EQUAL;
            p->native = vk::create_raster_pipeline(_device->native, std::move(*va), std::move(*fa), state);
            _cache[key.str()] = p;
            return p;
        } catch (const vk::Failure &e) {
            auto diagnostic = e.error;
            diagnostic.generated_source = std::move(diagnostic_source);
            return std::unexpected(diagnostic);
        }
    }
};
} // namespace
std::expected<std::shared_ptr<runes::detail::DeviceExtension>, Error>
create_vulkan_raster_extension(const std::shared_ptr<runes::detail::DeviceImpl> &device) {
    auto implementation = std::dynamic_pointer_cast<vk::VulkanDevice>(device);
    if (!implementation)
        return std::unexpected(vk::error("device has no Vulkan raster extension", ErrorCode::unsupported));
    return std::make_shared<VulkanGraphicsDevice>(std::move(implementation));
}
} // namespace runes::graphics
