#include <chrono>
#include <runes/ir/passes/pipeline.hpp>
#include <runes/codegen/msl_graphics.hpp>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <runes/graphics.hpp>
#include <runes/backends/metal.hpp>
#include "metal_resource.hpp"
#include "metal_compile_options.hpp"

#include <algorithm>
#include <cstring>
#include <future>
#include <mutex>
#include <unordered_map>

namespace runes::metal::detail {
namespace {

[[nodiscard]] std::string raster_from_ns(NSString *text) {
    if (text == nil || text.UTF8String == nullptr) {
        return {};
    }
    return std::string{text.UTF8String};
}

[[nodiscard]] MTLCullMode metal_cull(graphics::CullMode mode) {
    switch (mode) {
    case graphics::CullMode::none:
        return MTLCullModeNone;
    case graphics::CullMode::front:
        return MTLCullModeFront;
    case graphics::CullMode::back:
        return MTLCullModeBack;
    }
    return MTLCullModeNone;
}

[[nodiscard]] MTLCompareFunction metal_compare(graphics::CompareFunction function) {
    switch (function) {
    case graphics::CompareFunction::always:
        return MTLCompareFunctionAlways;
    case graphics::CompareFunction::less:
        return MTLCompareFunctionLess;
    case graphics::CompareFunction::less_equal:
        return MTLCompareFunctionLessEqual;
    }
    return MTLCompareFunctionAlways;
}

class MetalRenderPipeline final : public graphics::RenderPipelineImpl {
  public:
    using graphics::RenderPipelineImpl::RenderPipelineImpl;
    codegen::BindingLayout vertex_bindings;
    codegen::BindingLayout fragment_bindings;
    __strong id<MTLFunction> vertex_arguments{nil};
    __strong id<MTLFunction> fragment_arguments{nil};
    __strong id<MTLLibrary> library{nil};
    __strong id<MTLRenderPipelineState> state{nil};
    __strong id<MTLRenderPipelineState> state_with_depth{nil};
    __strong id<MTLDepthStencilState> depth_state{nil};
};

class MetalRenderPassCommand final : public runes::rhi::ExtensionCommand {
    graphics::RenderPassCommand _command;

  public:
    explicit MetalRenderPassCommand(graphics::RenderPassCommand command) : _command{std::move(command)} {}
    std::vector<runes::rhi::ResourceUsage> resource_usages() const override {
        return graphics::render_pass_resource_usages(_command);
    }
    std::expected<void, Error> validate(DeviceId device) const override {
        return graphics::validate_render_pass(_command, device);
    }
    std::expected<void, Error> encode(const runes::rhi::NativeCommandContext &context) const override {
        if (context.backend != runes::rhi::BackendKind::metal) {
            return std::unexpected(
                Error{.code = ErrorCode::unsupported, .message = "Metal raster command requires a Metal stream"});
        }
        @autoreleasepool {
            auto command_buffer = (__bridge id<MTLCommandBuffer>)context.command_buffer;
            auto device = command_buffer.device;
            auto resource_buffer = [](runes::rhi::BufferState &state) { return native_buffer(state); };
            auto vertex_buffer = [&](graphics::VertexBufferState &state) { return resource_buffer(*state.storage); };
            auto index_buffer = [&](graphics::IndexBufferState &state) { return resource_buffer(*state.storage); };
            auto texture = [](runes::rhi::TextureState &state) {
                return (__bridge id<MTLTexture>)state.native_handle();
            };
            auto sampler = [](runes::rhi::SamplerState &state) {
                return (__bridge id<MTLSamplerState>)state.native_handle();
            };
            auto depth_texture = [&](graphics::DepthTargetState &state) { return texture(*state.storage); };
            auto bind_stage_resources = [&](id<MTLRenderCommandEncoder> encoder, const ir::Function &function,
                                            const std::vector<runes::rhi::ResourceBinding> &bindings, bool vertex_stage,
                                            const codegen::BindingLayout &layout,
                                            id<MTLFunction> stage) -> std::expected<void, Error> {
                std::array<std::uint32_t, 32> sizes{};
                id<MTLArgumentEncoder> arguments = nil;
                if (layout.uses_argument_buffer) {
                    const auto slot = layout.argument_buffer_slot;
                    arguments = [stage newArgumentEncoderWithBufferIndex:slot];
                    id<MTLBuffer> storage = arguments == nil ? nil :
                        [device newBufferWithLength:arguments.encodedLength options:MTLResourceStorageModeShared];
                    if (storage == nil)
                        return std::unexpected(Error{.code = ErrorCode::execution_failed,
                                                     .message = "Metal could not allocate raster texture table storage"});
                    std::memset(storage.contents, 0, storage.length);
                    [arguments setArgumentBuffer:storage offset:0];
                    if (vertex_stage) [encoder setVertexBuffer:storage offset:0 atIndex:slot];
                    else [encoder setFragmentBuffer:storage offset:0 atIndex:slot];
                }
                for (std::size_t i = 0; i < bindings.size(); ++i) {
                    const auto &parameter = function.parameters[i];
                    const auto &binding = bindings[i];
                    switch (parameter.kind) {
                    case runes::ParameterKind::buffer:
                    case runes::ParameterKind::uniform: {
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
                    case runes::ParameterKind::texture: {
                        if (parameter.texture_count) {
                            const auto stages = vertex_stage ? MTLRenderStageVertex : MTLRenderStageFragment;
                            auto result = encode_texture_table(arguments, layout.parameters[i].slot,
                                parameter.texture_count, *binding.texture, [&](id<MTLTexture> image, MTLResourceUsage read) {
                                    [encoder useResource:image usage:read stages:stages];
                                });
                            if (!result) return result;
                            break;
                        }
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
                    case runes::ParameterKind::sampler: {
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
                    case runes::ParameterKind::value:
                        return std::unexpected(Error{.code = ErrorCode::unsupported,
                                                     .message = "dispatch values require a compute kernel"});
                    case runes::ParameterKind::acceleration_structure:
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

            const auto &render_pass = _command;
            {
                auto color_texture = texture(*render_pass.color);
                if (color_texture == nil) {
                    return std::unexpected(
                        Error{.code = ErrorCode::execution_failed, .message = "Metal color target allocation failed"});
                }
                auto pass = [MTLRenderPassDescriptor renderPassDescriptor];
                pass.colorAttachments[0].texture = color_texture;
                pass.colorAttachments[0].storeAction = MTLStoreActionStore;
                if (render_pass.descriptor.clear) {
                    pass.colorAttachments[0].loadAction = MTLLoadActionClear;
                    pass.colorAttachments[0].clearColor =
                        MTLClearColorMake(render_pass.descriptor.clear_color[0], render_pass.descriptor.clear_color[1],
                                          render_pass.descriptor.clear_color[2], render_pass.descriptor.clear_color[3]);
                } else {
                    pass.colorAttachments[0].loadAction = MTLLoadActionLoad;
                }
                if (render_pass.depth) {
                    auto value = depth_texture(*render_pass.depth);
                    if (value == nil) {
                        return std::unexpected(Error{.code = ErrorCode::execution_failed,
                                                     .message = "Metal depth target allocation failed"});
                    }
                    pass.depthAttachment.texture = value;
                    pass.depthAttachment.storeAction = MTLStoreActionStore;
                    if (render_pass.descriptor.clear) {
                        pass.depthAttachment.loadAction = MTLLoadActionClear;
                        pass.depthAttachment.clearDepth = render_pass.descriptor.clear_depth;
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
                for (const auto &command : render_pass.draws) {
                    auto pipeline = std::dynamic_pointer_cast<MetalRenderPipeline>(command.pipeline);
                    if (!pipeline) {
                        [encoder endEncoding];
                        return std::unexpected(Error{.code = ErrorCode::invalid_binding,
                            .message = "graphics pipeline belongs to another backend"});
                    }
                    [encoder setRenderPipelineState:render_pass.depth ? pipeline->state_with_depth : pipeline->state];
                    [encoder setCullMode:metal_cull(pipeline->descriptor.cull)];
                    [encoder setFrontFacingWinding:pipeline->descriptor.front_face == graphics::FrontFace::counter_clockwise
                                                       ? MTLWindingCounterClockwise
                                                       : MTLWindingClockwise];
                    [encoder setDepthStencilState:pipeline->depth_state];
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
                                                           pipeline->vertex_bindings, pipeline->vertex_arguments);
                        !result) {
                        [encoder endEncoding];
                        return result;
                    }
                    if (auto result = bind_stage_resources(encoder, *pipeline->fragment, command.fragment_resources, false,
                                                           pipeline->fragment_bindings, pipeline->fragment_arguments);
                        !result) {
                        [encoder endEncoding];
                        return result;
                    }
                    const auto index_type =
                        command.indices->type == graphics::IndexType::u16 ? MTLIndexTypeUInt16 : MTLIndexTypeUInt32;
                    const auto index_size =
                        command.indices->type == graphics::IndexType::u16 ? sizeof(std::uint16_t) : sizeof(std::uint32_t);
                    [encoder drawIndexedPrimitives:MTLPrimitiveTypeTriangle
                                        indexCount:command.index_count
                                         indexType:index_type
                                       indexBuffer:ib
                                 indexBufferOffset:command.first_index * index_size
                                     instanceCount:command.instance_count];
                }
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

class MetalGraphicsDevice final : public graphics::GraphicsDeviceImpl {
    std::shared_ptr<runes::rhi::DeviceImpl> _owner;
    __strong id<MTLDevice> _device;
    std::mutex _cache_mutex;
    std::unordered_map<std::uint64_t, std::weak_ptr<MetalRenderPipeline>> _cache;

  public:
    explicit MetalGraphicsDevice(std::shared_ptr<runes::rhi::DeviceImpl> owner)
        : _owner{std::move(owner)}, _device{(__bridge id<MTLDevice>)_owner->native_handle()} {}
    std::string name() const override { return "Metal Graphics: " + raster_from_ns(_device.name); }
    std::shared_ptr<runes::rhi::DeviceImpl> device() const override { return _owner; }
    std::expected<std::shared_ptr<runes::rhi::ExtensionCommand>, Error> encode(graphics::RenderPassCommand command) override {
        return std::make_shared<MetalRenderPassCommand>(std::move(command));
    }
    [[nodiscard]] std::expected<std::shared_ptr<graphics::RenderPipelineImpl>, Error>
    compile(const graphics::RasterCompileRequest &request) override {
        auto vertex = request.vertex->function, fragment = request.fragment->function;
        const auto features = _owner->capabilities().texture_tables;
        if (auto valid = validate_texture_tables(*vertex, features); !valid) return std::unexpected(valid.error());
        if (auto valid = validate_texture_tables(*fragment, features); !valid) return std::unexpected(valid.error());
        auto layout = request.layout;
        auto descriptor = request.descriptor;
        auto *diagnostics = request.options.diagnostics;
        if (diagnostics) diagnostics->backend_cache_lookup = true;
        @autoreleasepool {
            const auto key = graphics::pipeline_cache_key(request);
            {
                std::scoped_lock lock{_cache_mutex};
                if (const auto found = _cache.find(key); found != _cache.end()) {
                    if (auto cached = found->second.lock()) {
                        if (diagnostics) diagnostics->backend_cache_hit = true;
                        return cached;
                    }
                }
            }

            const auto codegen_begin = std::chrono::steady_clock::now();
            auto artifact = codegen::compile_graphics_msl(*vertex, *fragment, layout);
            if (diagnostics) diagnostics->graphics_codegen_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - codegen_begin).count();
            if (!artifact) {
                return std::unexpected(artifact.error());
            }
            auto *source = &artifact->source;
            NSString *source_string = [[NSString alloc] initWithBytes:source->data()
                                                               length:source->size()
                                                             encoding:NSUTF8StringEncoding];
            const auto native_begin = std::chrono::steady_clock::now();
            NSError *library_error = nil;
            auto compile_options = [[MTLCompileOptions alloc] init];
            configure_math_options(compile_options, request.options.fast_math);
            id<MTLLibrary> library = [_device newLibraryWithSource:source_string
                                                           options:compile_options
                                                             error:&library_error];
            if (library == nil) {
                return std::unexpected(Error{
                    .code = ErrorCode::compilation_failed,
                    .message =
                        "Metal failed to compile graphics MSL: " + raster_from_ns(library_error.localizedDescription),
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
                    .message = "Metal failed to create graphics pipeline: " +
                               raster_from_ns(pipeline_error.localizedDescription),
                    .generated_source = *source,
                });
            }

            id<MTLRenderPipelineState> state_with_depth = state;
            if (!descriptor.depth.enabled) {
                pipeline_descriptor.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
                state_with_depth = [_device newRenderPipelineStateWithDescriptor:pipeline_descriptor error:&pipeline_error];
                if (state_with_depth == nil)
                    return std::unexpected(Error{.code = ErrorCode::compilation_failed,
                        .message = "Metal failed to create graphics pipeline with depth attachment: " +
                            raster_from_ns(pipeline_error.localizedDescription), .generated_source = *source});
            }
            id<MTLDepthStencilState> depth_state = nil;
            {
                auto depth_descriptor = [[MTLDepthStencilDescriptor alloc] init];
                depth_descriptor.depthCompareFunction = descriptor.depth.enabled ? metal_compare(descriptor.depth.compare) : MTLCompareFunctionAlways;
                depth_descriptor.depthWriteEnabled = descriptor.depth.enabled && descriptor.depth.write_enabled;
                depth_state = [_device newDepthStencilStateWithDescriptor:depth_descriptor];
                if (depth_state == nil) {
                    return std::unexpected(Error{
                        .code = ErrorCode::compilation_failed,
                        .message = "Metal failed to create depth state",
                    });
                }
            }

            if (diagnostics) diagnostics->native_pipeline_creation_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - native_begin).count();
            auto pipeline = std::make_shared<MetalRenderPipeline>(request);
            pipeline->owner = _owner;
            pipeline->device_id = _owner->device_id();
            pipeline->vertex_bindings = std::move(artifact->vertex_bindings);
            pipeline->fragment_bindings = std::move(artifact->fragment_bindings);
            if (pipeline->vertex_bindings.uses_argument_buffer) pipeline->vertex_arguments = vertex_function;
            if (pipeline->fragment_bindings.uses_argument_buffer) pipeline->fragment_arguments = fragment_function;
            pipeline->layout = std::move(layout);
            pipeline->descriptor = descriptor;
            pipeline->generated_source = std::move(*source);
            pipeline->library = library;
            pipeline->state = state;
            pipeline->state_with_depth = state_with_depth;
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

std::expected<std::shared_ptr<runes::rhi::DeviceExtension>, Error>
create_metal_raster_extension(const std::shared_ptr<runes::rhi::DeviceImpl> &device) {
    if (!device || device->kind() != runes::rhi::BackendKind::metal || !device->capabilities().native_graphics) {
        return std::unexpected(
            Error{.code = ErrorCode::unsupported, .message = "this device has no supported raster extension"});
    }
    return std::make_shared<MetalGraphicsDevice>(device);
}

} // namespace runes::metal::detail
