#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <runes/graphics.hpp>
#include <runes/metal.hpp>
#include "metal_resource.hpp"
#include "metal_compile_options.hpp"

#include <algorithm>
#include <cstring>
#include <future>
#include <mutex>
#include <unordered_map>

namespace runes::graphics {
namespace {

[[nodiscard]] std::string from_ns(NSString *text) {
    if (text == nil || text.UTF8String == nullptr) {
        return {};
    }
    return std::string{text.UTF8String};
}

[[nodiscard]] MTLCullMode metal_cull(CullMode mode) {
    switch (mode) {
    case CullMode::none:
        return MTLCullModeNone;
    case CullMode::front:
        return MTLCullModeFront;
    case CullMode::back:
        return MTLCullModeBack;
    }
    return MTLCullModeNone;
}

[[nodiscard]] MTLCompareFunction metal_compare(CompareFunction function) {
    switch (function) {
    case CompareFunction::always:
        return MTLCompareFunctionAlways;
    case CompareFunction::less:
        return MTLCompareFunctionLess;
    case CompareFunction::less_equal:
        return MTLCompareFunctionLessEqual;
    }
    return MTLCompareFunctionAlways;
}

class MetalRenderPipeline final : public detail::RenderPipelineImpl {
  public:
    __strong id<MTLLibrary> library{nil};
    __strong id<MTLRenderPipelineState> state{nil};
    __strong id<MTLDepthStencilState> depth_state{nil};
};

[[nodiscard]] std::uint64_t pipeline_key(const ir::Function &vertex, const ir::Function &fragment,
                                         const VertexLayout &layout, const PipelineDesc &descriptor) {
    auto hash = ir::preparation_cache_hash(vertex, descriptor.optimize_ir, false);
    auto mix = [&](std::uint64_t value) { hash ^= value + 0x9e3779b97f4a7c15ull + (hash << 6u) + (hash >> 2u); };
    mix(ir::preparation_cache_hash(fragment, descriptor.optimize_ir, false));
    mix(layout.stride());
    for (const auto &attribute : layout.attributes()) {
        mix(attribute.location);
        mix(attribute.offset);
        mix(static_cast<std::uint8_t>(attribute.type.scalar));
        mix(attribute.type.lanes);
        mix(attribute.type.columns);
    }
    mix(static_cast<std::uint8_t>(descriptor.cull));
    mix(static_cast<std::uint8_t>(descriptor.front_face));
    mix(descriptor.blend.enabled);
    mix(descriptor.depth.enabled);
    mix(descriptor.depth.write_enabled);
    mix(static_cast<std::uint8_t>(descriptor.depth.compare));
    return hash;
}

class MetalDrawCommand final : public runes::detail::ExtensionCommand {
    detail::DrawCommand _command;

  public:
    explicit MetalDrawCommand(detail::DrawCommand command) : _command{std::move(command)} {}
    std::vector<runes::detail::ResourceUsage> resource_usages() const override {
        return detail::draw_resource_usages(_command);
    }
    std::expected<void, Error> validate(DeviceId device) const override {
        if (!_command.pipeline || _command.pipeline->device_id != device) {
            return std::unexpected(Error{.code = ErrorCode::invalid_binding,
                                         .message = "graphics pipeline belongs to a different device"});
        }
        for (const auto &usage : resource_usages()) {
            if (!usage.resource || usage.resource->device_id != device) {
                return std::unexpected(Error{.code = ErrorCode::invalid_binding,
                                             .message = "graphics resource belongs to a different device"});
            }
        }
        return {};
    }
    std::expected<void, Error> encode(const runes::detail::NativeCommandContext &context) const override {
        if (context.backend != runes::detail::BackendKind::metal) {
            return std::unexpected(
                Error{.code = ErrorCode::unsupported, .message = "Metal raster command requires a Metal stream"});
        }
        @autoreleasepool {
            auto command_buffer = (__bridge id<MTLCommandBuffer>)context.command_buffer;
            auto device = command_buffer.device;
            auto resource_buffer = [](runes::detail::BufferState &state) { return metal::native_buffer(state); };
            auto vertex_buffer = [&](detail::VertexBufferState &state) { return resource_buffer(*state.storage); };
            auto index_buffer = [&](detail::IndexBufferState &state) { return resource_buffer(*state.storage); };
            auto texture = [](runes::detail::TextureState &state) {
                return (__bridge id<MTLTexture>)state.native_handle();
            };
            auto sampler = [](runes::detail::SamplerState &state) {
                return (__bridge id<MTLSamplerState>)state.native_handle();
            };
            auto depth_texture = [&](detail::DepthTargetState &state) { return texture(*state.storage); };
            auto bind_stage_resources = [&](id<MTLRenderCommandEncoder> encoder, const ir::Function &function,
                                            const std::vector<runes::detail::ResourceBinding> &bindings,
                                            bool vertex_stage,
                                            const codegen::BindingLayout &layout) -> std::expected<void, Error> {
                std::array<std::uint32_t, 32> sizes{};
                for (std::size_t i = 0; i < bindings.size(); ++i) {
                    const auto &parameter = function.parameters[i];
                    const auto &binding = bindings[i];
                    switch (parameter.kind) {
                    case ir::ParameterKind::buffer:
                    case ir::ParameterKind::uniform: {
                        auto buffer = resource_buffer(*binding.buffer);
                        if (buffer == nil) {
                            return std::unexpected(Error{.code = ErrorCode::execution_failed,
                                                         .message = "Metal graphics buffer allocation failed"});
                        }
                        const auto slot = layout.parameters[i].slot;
                        if (vertex_stage) {
                            [encoder setVertexBuffer:buffer offset:0 atIndex:slot];
                        } else {
                            [encoder setFragmentBuffer:buffer offset:0 atIndex:slot];
                        }
                        sizes[i] = static_cast<std::uint32_t>(binding.buffer->count);
                        break;
                    }
                    case ir::ParameterKind::texture: {
                        auto value = texture(*binding.texture);
                        if (value == nil) {
                            return std::unexpected(Error{.code = ErrorCode::execution_failed,
                                                         .message = "Metal graphics texture allocation failed"});
                        }
                        if (vertex_stage) {
                            [encoder setVertexTexture:value atIndex:layout.parameters[i].slot];
                        } else {
                            [encoder setFragmentTexture:value atIndex:layout.parameters[i].slot];
                        }
                        break;
                    }
                    case ir::ParameterKind::sampler: {
                        auto value = sampler(*binding.sampler);
                        if (value == nil) {
                            return std::unexpected(Error{.code = ErrorCode::execution_failed,
                                                         .message = "Metal graphics sampler allocation failed"});
                        }
                        if (vertex_stage) {
                            [encoder setVertexSamplerState:value atIndex:layout.parameters[i].slot];
                        } else {
                            [encoder setFragmentSamplerState:value atIndex:layout.parameters[i].slot];
                        }
                        break;
                    }
                    case ir::ParameterKind::acceleration_structure:
                        return std::unexpected(
                            Error{.code = ErrorCode::unsupported,
                                  .message = "Metal acceleration structures require a compute kernel"});
                    }
                }
                auto params = [device newBufferWithBytes:sizes.data()
                                                  length:sizeof(sizes)
                                                 options:MTLResourceStorageModeShared];
                if (params == nil) {
                    return std::unexpected(Error{.code = ErrorCode::execution_failed,
                                                 .message = "Metal graphics parameter allocation failed"});
                }
                if (vertex_stage) {
                    [encoder setVertexBuffer:params offset:0 atIndex:layout.metadata_buffer_slot];
                } else {
                    [encoder setFragmentBuffer:params offset:0 atIndex:layout.metadata_buffer_slot];
                }
                return {};
            };

            const auto &command = _command;
            {
                auto pipeline = std::dynamic_pointer_cast<MetalRenderPipeline>(command.pipeline);
                if (!pipeline) {
                    return std::unexpected(Error{.code = ErrorCode::invalid_binding,
                                                 .message = "graphics pipeline belongs to another backend"});
                }
                auto color_texture = texture(*command.color);
                if (color_texture == nil) {
                    return std::unexpected(
                        Error{.code = ErrorCode::execution_failed, .message = "Metal color target allocation failed"});
                }
                auto pass = [MTLRenderPassDescriptor renderPassDescriptor];
                pass.colorAttachments[0].texture = color_texture;
                pass.colorAttachments[0].storeAction = MTLStoreActionStore;
                if (command.first_in_pass && command.pass.clear) {
                    pass.colorAttachments[0].loadAction = MTLLoadActionClear;
                    pass.colorAttachments[0].clearColor =
                        MTLClearColorMake(command.pass.clear_color[0], command.pass.clear_color[1],
                                          command.pass.clear_color[2], command.pass.clear_color[3]);
                } else {
                    pass.colorAttachments[0].loadAction = MTLLoadActionLoad;
                }
                if (command.depth) {
                    auto value = depth_texture(*command.depth);
                    if (value == nil) {
                        return std::unexpected(Error{.code = ErrorCode::execution_failed,
                                                     .message = "Metal depth target allocation failed"});
                    }
                    pass.depthAttachment.texture = value;
                    pass.depthAttachment.storeAction = MTLStoreActionStore;
                    if (command.first_in_pass && command.pass.clear) {
                        pass.depthAttachment.loadAction = MTLLoadActionClear;
                        pass.depthAttachment.clearDepth = command.pass.clear_depth;
                    } else {
                        pass.depthAttachment.loadAction = MTLLoadActionLoad;
                    }
                }

                id<MTLRenderCommandEncoder> encoder = [command_buffer renderCommandEncoderWithDescriptor:pass];
                if (encoder == nil) {
                    return std::unexpected(Error{.code = ErrorCode::execution_failed,
                                                 .message = "Metal could not create a render encoder"});
                }
                for (auto fence : context.wait_fences) {
                    [encoder waitForFence:(__bridge id<MTLFence>)fence beforeStages:MTLRenderStageVertex];
                }
                [encoder setRenderPipelineState:pipeline->state];
                [encoder setCullMode:metal_cull(pipeline->descriptor.cull)];
                [encoder setFrontFacingWinding:pipeline->descriptor.front_face == FrontFace::counter_clockwise
                                                   ? MTLWindingCounterClockwise
                                                   : MTLWindingClockwise];
                if (pipeline->depth_state != nil) {
                    [encoder setDepthStencilState:pipeline->depth_state];
                }
                [encoder setViewport:MTLViewport{command.viewport.x, command.viewport.y, command.viewport.width,
                                                 command.viewport.height, command.viewport.near_depth,
                                                 command.viewport.far_depth}];
                [encoder setScissorRect:MTLScissorRect{command.scissor.x, command.scissor.y, command.scissor.width,
                                                       command.scissor.height}];

                auto vb = vertex_buffer(*command.vertices);
                auto ib = index_buffer(*command.indices);
                if (vb == nil || ib == nil) {
                    [encoder endEncoding];
                    return std::unexpected(Error{.code = ErrorCode::execution_failed,
                                                 .message = "Metal geometry buffer allocation failed"});
                }
                [encoder setVertexBuffer:vb offset:0 atIndex:0];
                if (auto result = bind_stage_resources(encoder, *pipeline->vertex, command.vertex_resources, true,
                                                       pipeline->vertex_bindings);
                    !result) {
                    [encoder endEncoding];
                    return result;
                }
                if (auto result = bind_stage_resources(encoder, *pipeline->fragment, command.fragment_resources, false,
                                                       pipeline->fragment_bindings);
                    !result) {
                    [encoder endEncoding];
                    return result;
                }
                const auto index_type =
                    command.indices->type == detail::IndexType::u16 ? MTLIndexTypeUInt16 : MTLIndexTypeUInt32;
                const auto index_size =
                    command.indices->type == detail::IndexType::u16 ? sizeof(std::uint16_t) : sizeof(std::uint32_t);
                [encoder drawIndexedPrimitives:MTLPrimitiveTypeTriangle
                                    indexCount:command.index_count
                                     indexType:index_type
                                   indexBuffer:ib
                             indexBufferOffset:command.first_index * index_size
                                 instanceCount:command.instance_count];
                if (context.signal_fence) {
                    [encoder updateFence:(__bridge id<MTLFence>)context.signal_fence
                             afterStages:MTLRenderStageFragment];
                }
                [encoder endEncoding];
            }

            return {};
        }
    }
};

class MetalGraphicsDevice final : public detail::GraphicsDeviceImpl {
    std::shared_ptr<runes::detail::DeviceImpl> _owner;
    __strong id<MTLDevice> _device;
    std::mutex _cache_mutex;
    std::unordered_map<std::uint64_t, std::weak_ptr<MetalRenderPipeline>> _cache;

  public:
    explicit MetalGraphicsDevice(std::shared_ptr<runes::detail::DeviceImpl> owner)
        : _owner{std::move(owner)}, _device{(__bridge id<MTLDevice>)_owner->native_handle()} {}
    std::string name() const override { return "Metal Graphics: " + from_ns(_device.name); }
    std::shared_ptr<runes::detail::DeviceImpl> device() const override { return _owner; }
    std::expected<std::shared_ptr<runes::detail::ExtensionCommand>, Error>
    encode(detail::DrawCommand command) override {
        return std::make_shared<MetalDrawCommand>(std::move(command));
    }
    [[nodiscard]] std::expected<std::shared_ptr<detail::RenderPipelineImpl>, Error>
    compile(std::shared_ptr<const ir::Function> vertex, std::shared_ptr<const ir::Function> fragment,
            VertexLayout layout, PipelineDesc descriptor) override {
        @autoreleasepool {
            const auto key = pipeline_key(*vertex, *fragment, layout, descriptor);
            {
                std::scoped_lock lock{_cache_mutex};
                if (const auto found = _cache.find(key); found != _cache.end()) {
                    if (auto cached = found->second.lock()) {
                        return cached;
                    }
                }
            }

            auto artifact = detail::compile_graphics_msl(*vertex, *fragment, layout);
            if (!artifact) {
                return std::unexpected(artifact.error());
            }
            auto *source = &artifact->source;
            NSString *source_string = [[NSString alloc] initWithBytes:source->data()
                                                               length:source->size()
                                                             encoding:NSUTF8StringEncoding];
            NSError *library_error = nil;
            auto compile_options = [[MTLCompileOptions alloc] init];
            metal::configure_math_options(compile_options);
            id<MTLLibrary> library = [_device newLibraryWithSource:source_string
                                                           options:compile_options
                                                             error:&library_error];
            if (library == nil) {
                return std::unexpected(Error{
                    .code = ErrorCode::compilation_failed,
                    .message = "Metal failed to compile graphics MSL: " + from_ns(library_error.localizedDescription),
                    .generated_source = *source,
                });
            }

            id<MTLFunction> vertex_function = [library newFunctionWithName:@"runes_vertex_main"];
            id<MTLFunction> fragment_function = [library newFunctionWithName:@"runes_fragment_main"];
            if (vertex_function == nil || fragment_function == nil) {
                return std::unexpected(Error{
                    .code = ErrorCode::compilation_failed,
                    .message = "generated graphics library is missing an entry point",
                    .generated_source = *source,
                });
            }

            auto pipeline_descriptor = [[MTLRenderPipelineDescriptor alloc] init];
            pipeline_descriptor.vertexFunction = vertex_function;
            pipeline_descriptor.fragmentFunction = fragment_function;
            auto color = pipeline_descriptor.colorAttachments[0];
            color.pixelFormat = MTLPixelFormatRGBA32Float;
            color.blendingEnabled = descriptor.blend.enabled;
            if (descriptor.blend.enabled) {
                color.rgbBlendOperation = MTLBlendOperationAdd;
                color.alphaBlendOperation = MTLBlendOperationAdd;
                color.sourceRGBBlendFactor = MTLBlendFactorSourceAlpha;
                color.sourceAlphaBlendFactor = MTLBlendFactorOne;
                color.destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
                color.destinationAlphaBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
            }
            if (descriptor.depth.enabled) {
                pipeline_descriptor.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
            }

            NSError *pipeline_error = nil;
            id<MTLRenderPipelineState> state = [_device newRenderPipelineStateWithDescriptor:pipeline_descriptor
                                                                                       error:&pipeline_error];
            if (state == nil) {
                return std::unexpected(Error{
                    .code = ErrorCode::compilation_failed,
                    .message =
                        "Metal failed to create graphics pipeline: " + from_ns(pipeline_error.localizedDescription),
                    .generated_source = *source,
                });
            }

            id<MTLDepthStencilState> depth_state = nil;
            if (descriptor.depth.enabled) {
                auto depth_descriptor = [[MTLDepthStencilDescriptor alloc] init];
                depth_descriptor.depthCompareFunction = metal_compare(descriptor.depth.compare);
                depth_descriptor.depthWriteEnabled = descriptor.depth.write_enabled;
                depth_state = [_device newDepthStencilStateWithDescriptor:depth_descriptor];
                if (depth_state == nil) {
                    return std::unexpected(Error{
                        .code = ErrorCode::compilation_failed,
                        .message = "Metal failed to create depth state",
                    });
                }
            }

            auto pipeline = std::make_shared<MetalRenderPipeline>();
            pipeline->owner = _owner;
            pipeline->device_id = _owner->device_id();
            pipeline->vertex_bindings = std::move(artifact->vertex_bindings);
            pipeline->fragment_bindings = std::move(artifact->fragment_bindings);
            pipeline->vertex = std::move(vertex);
            pipeline->fragment = std::move(fragment);
            pipeline->layout = std::move(layout);
            pipeline->descriptor = descriptor;
            pipeline->generated_source = std::move(*source);
            pipeline->library = library;
            pipeline->state = state;
            pipeline->depth_state = depth_state;
            {
                std::scoped_lock lock{_cache_mutex};
                _cache[key] = pipeline;
            }
            return pipeline;
        }
    }
};

} // namespace

std::expected<std::shared_ptr<runes::detail::DeviceExtension>, Error>
create_metal_raster_extension(const std::shared_ptr<runes::detail::DeviceImpl> &device) {
    if (!device || device->kind() != runes::detail::BackendKind::metal || !device->capabilities().native_graphics) {
        return std::unexpected(
            Error{.code = ErrorCode::unsupported, .message = "this device has no supported raster extension"});
    }
    return std::make_shared<MetalGraphicsDevice>(device);
}

} // namespace runes::graphics
