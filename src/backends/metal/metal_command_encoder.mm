#include "metal_command_encoder.hpp"
#include "metal_compiler.hpp"
#ifdef RUNES_BACKEND_RAYTRACING
#include "metal_ray_resource.hpp"
#endif
#include <algorithm>
#include <array>
#include <cstring>

namespace runes::metal::detail {

std::expected<void, Error> MetalCommandEncoder::encode(const rhi::RecordedCommand &recorded,
                                                       const rhi::NativeCommandContext &context,
                                                       std::vector<PendingReadback> &readbacks) {
    auto cb = (__bridge id<MTLCommandBuffer>)context.command_buffer;
    if (const auto *extension = std::get_if<std::shared_ptr<rhi::ExtensionCommand>>(&recorded)) {
        return (*extension)->encode(context);
    }
    if (const auto *command = std::get_if<rhi::DispatchCommand>(&recorded)) {
        auto pipeline = std::dynamic_pointer_cast<MetalPipeline>(command->pipeline);
        if (pipeline) {
            auto specialized = specialize_aliases(pipeline, command->bindings);
            if (!specialized) return std::unexpected(specialized.error());
            pipeline = std::move(*specialized);
        }
        if (!pipeline || pipeline->block_size.volume() > pipeline->program->state.maxTotalThreadsPerThreadgroup) {
            return std::unexpected(Error{.code = ErrorCode::invalid_binding,
                                         .message = "invalid Metal pipeline or threadgroup size"});
        }
        id<MTLComputeCommandEncoder> encoder = nil;
        if (samples && profile) {
            auto pass = [MTLComputePassDescriptor computePassDescriptor];
            auto attachment = pass.sampleBufferAttachments[0];
            attachment.sampleBuffer = samples;
            attachment.startOfEncoderSampleIndex = sample_index;
            attachment.endOfEncoderSampleIndex = sample_index + 1;
            encoder = [cb computeCommandEncoderWithDescriptor:pass];
        } else {
            encoder = [cb computeCommandEncoder];
        }
        if (profile) encoder.label = [NSString stringWithUTF8String:profile->label.c_str()];
        if (encoder == nil) {
            return std::unexpected(Error{.code = ErrorCode::execution_failed,
                                         .message = "Metal could not create a compute encoder"});
        }
        for (auto fence : context.wait_fences) {
            [encoder waitForFence:(__bridge id<MTLFence>)fence];
        }
        [encoder setComputePipelineState:pipeline->program->state];
        std::vector<std::pair<id<MTLResource>, MTLResourceUsage>> indirect_resources;
        const auto use_resource = [&](id<MTLResource> resource, MTLResourceUsage usage) {
            // Explicit arguments can alias with different access modes. Declare
            // the combined usage once for each native resource in this dispatch.
            const auto found = std::find_if(indirect_resources.begin(), indirect_resources.end(),
                [&](const auto &entry) { return entry.first == resource; });
            if (found == indirect_resources.end()) { indirect_resources.emplace_back(resource, usage); }
            else { found->second |= usage; }
        };
        // Argument encoders hold mutable destination state. Each dispatch gets its
        // own encoder and storage, even when streams share a cached pipeline.
        id<MTLArgumentEncoder> arguments = nil;
        if (pipeline->program->binding_layout.uses_argument_buffer) {
            arguments = [pipeline->program->argument_function newArgumentEncoderWithBufferIndex:0];
            auto storage = arguments == nil ? nil :
                [_device newBufferWithLength:arguments.encodedLength options:MTLResourceStorageModeShared];
            if (storage == nil) {
                [encoder endEncoding];
                return std::unexpected(Error{.code = ErrorCode::execution_failed,
                    .message = "Metal could not allocate compute argument storage"});
            }
            std::memset(storage.contents, 0, storage.length);
            [arguments setArgumentBuffer:storage offset:0];
            // The command buffer retains directly bound storage until completion.
            [encoder setBuffer:storage offset:0 atIndex:0];
        }
        for (std::size_t i = 0; i < command->bindings.size(); ++i) {
            const auto &binding = command->bindings[i];
            const auto slot = pipeline->program->binding_layout.parameters[i].slot;
            const auto access = pipeline->parameter_access[i];
            const auto usage = access == runes::ResourceAccess::read    ? MTLResourceUsageRead
                               : access == runes::ResourceAccess::write ? MTLResourceUsageWrite
                                                                        : MTLResourceUsageRead | MTLResourceUsageWrite;
            if (binding.buffer) {
                auto resource = native_buffer(*binding.buffer);
                if (arguments != nil) {
                    [arguments setBuffer:resource offset:0 atIndex:slot];
                    use_resource(resource, usage);
                } else { [encoder setBuffer:resource offset:0 atIndex:slot]; }
            } else if (binding.texture) {
                const auto count = pipeline->function->parameters[i].texture_count;
                if (count) {
                    // Tables are read-only. Declare their children directly so a
                    // large array avoids the per-dispatch linear alias search.
                    auto result = encode_texture_table(arguments, slot, count, *binding.texture,
                        [&](id<MTLTexture> image, MTLResourceUsage read) { [encoder useResource:image usage:read]; });
                    if (!result) {
                        [encoder endEncoding];
                        return result;
                    }
                    continue;
                }
                auto resource = native_texture(*binding.texture);
                if (arguments != nil) {
                    [arguments setTexture:resource atIndex:slot];
                    auto texture_usage = usage;
                    if (@available(macOS 13.0, *)) {
                        // Read includes sampling on macOS 13 and later.
                    } else if (std::any_of(pipeline->function->nodes.begin(),
                                          pipeline->function->nodes.end(),
                                          [i](const ir::Node &node) {
                                              return node.kind == ir::NodeKind::texture_sample_level &&
                                                     node.index == i;
                                          })) {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
                        texture_usage |= MTLResourceUsageSample;
#pragma clang diagnostic pop
                    }
                    use_resource(resource, texture_usage);
                } else { [encoder setTexture:resource atIndex:slot]; }
            } else if (binding.sampler) {
                auto resource = (__bridge id<MTLSamplerState>)binding.sampler->native_handle();
                if (arguments != nil) { [arguments setSamplerState:resource atIndex:slot]; }
                else { [encoder setSamplerState:resource atIndex:slot]; }
            } else if (binding.acceleration_structure) {
#ifdef RUNES_BACKEND_RAYTRACING
                auto accel = std::dynamic_pointer_cast<MetalAccelerationStructure>(binding.acceleration_structure);
                if (!accel || (pipeline->program->grouped_ray_queries ? !accel->scene_arguments : !accel->handle)) {
                    [encoder endEncoding];
                    return std::unexpected(Error{.code = ErrorCode::invalid_binding,
                        .message = "invalid Metal acceleration structure binding"});
                }
                if (pipeline->program->grouped_ray_queries) {
                    auto storage = accel->scene_arguments->handle;
                    if (arguments != nil) {
                        [arguments setBuffer:storage offset:0 atIndex:slot];
                        use_resource(storage, MTLResourceUsageRead);
                    } else
                        [encoder setBuffer:storage offset:0 atIndex:slot];
                } else if (arguments != nil) {
                    [arguments setAccelerationStructure:accel->handle atIndex:slot];
                    use_resource(accel->handle, MTLResourceUsageRead);
                } else {
                    [encoder setAccelerationStructure:accel->handle atBufferIndex:slot];
                }
                const auto use_part = [&](const MetalAccelerationStructure &part) {
                    use_resource(part.handle, MTLResourceUsageRead);
                    if (part.primitive_bases)
                        use_resource(part.primitive_bases->handle, MTLResourceUsageRead);
                    for (const auto &child : part.children) {
                        use_resource((__bridge id<MTLAccelerationStructure>)child->native_handle(),
                                     MTLResourceUsageRead);
                    }
                };
                if (accel->groups.empty())
                    use_part(*accel);
                else
                    for (const auto &part : accel->groups)
                        use_part(*part);
#else
                [encoder endEncoding];
                return std::unexpected(Error{.code = ErrorCode::unsupported,
                    .message = "Metal ray tracing was not built"});
#endif
            }
        }
        for (const auto &[resource, usage] : indirect_resources) {
            [encoder useResource:resource usage:usage];
        }
        // RunesParams begins with uint3, so Metal aligns the whole struct to 16 bytes.
        // Include tail padding even when the resource count is not a multiple of four.
        const auto header_words = 4 + std::max<std::size_t>(1, command->bindings.size());
        const auto param_words = (header_words + pipeline->program->binding_layout.value_words + 3) & ~std::size_t{3};
        if (param_words > _device.maxBufferLength / sizeof(std::uint32_t)) {
            [encoder endEncoding];
            return std::unexpected(Error{.code = ErrorCode::unsupported,
                                         .message = "shader metadata exceeds the Metal device allocation limit"});
        }
        // Both Metal upload paths copy their input before returning.
        std::array<std::uint32_t, 64> local;
        std::vector<std::uint32_t> large;
        std::span<std::uint32_t> params;
        if (param_words <= local.size()) {
            params = std::span{local}.first(param_words);
            std::fill(params.begin(), params.end(), 0u);
        } else {
            large.resize(param_words);
            params = large;
        }
        params[0] = command->dispatch.x;
        params[1] = command->dispatch.y;
        params[2] = command->dispatch.z;
        for (std::size_t i = 0; i < command->bindings.size(); ++i) {
            const auto &parameter = pipeline->program->binding_layout.parameters[i];
            if (parameter.kind == ParameterKind::value) {
                const auto &binding = command->bindings[i];
                if (binding.kind != ParameterKind::value ||
                    binding.value.size() != pipeline->function->parameters[i].element_type.storage_scalar_count() * 4) {
                    [encoder endEncoding];
                    return std::unexpected(Error{.code = ErrorCode::invalid_binding,
                                                 .message = "Metal dispatch value layout mismatch"});
                }
                std::memcpy(params.data() + header_words + parameter.slot, binding.value.data(), binding.value.size());
            } else if (command->bindings[i].buffer) {
                params[4 + i] = static_cast<std::uint32_t>(command->bindings[i].buffer->count);
            }
#ifdef RUNES_BACKEND_RAYTRACING
            else if (command->bindings[i].acceleration_structure) {
                const auto &accel =
                    static_cast<const MetalAccelerationStructure &>(*command->bindings[i].acceleration_structure);
                params[4 + i] = static_cast<std::uint32_t>(accel.groups.empty() ? 1 : accel.groups.size());
            }
#endif
        }
        const auto metadata_bytes = params.size() * sizeof(std::uint32_t);
        if (metadata_bytes <= 4096u) {
            [encoder setBytes:params.data() length:metadata_bytes
                      atIndex:pipeline->program->binding_layout.metadata_buffer_slot];
        } else {
            // Large argument tables and dispatch values can exceed the 4 KiB setBytes limit.
            auto metadata = [_device newBufferWithBytes:params.data() length:metadata_bytes
                                               options:MTLResourceStorageModeShared];
            if (metadata == nil) {
                [encoder endEncoding];
                return std::unexpected(Error{.code = ErrorCode::execution_failed,
                    .message = "Metal could not allocate compute metadata storage"});
            }
            [encoder setBuffer:metadata offset:0 atIndex:pipeline->program->binding_layout.metadata_buffer_slot];
        }
        [encoder dispatchThreads:MTLSizeMake(command->dispatch.x, command->dispatch.y, command->dispatch.z)
            threadsPerThreadgroup:MTLSizeMake(pipeline->block_size.x, pipeline->block_size.y,
                                              pipeline->block_size.z)];
        if (context.signal_fence) {
            [encoder updateFence:(__bridge id<MTLFence>)context.signal_fence];
        }
        [encoder endEncoding];
        return {};
    }

    auto encoder = [cb blitCommandEncoder];
    if (encoder == nil) {
        return std::unexpected(
            Error{.code = ErrorCode::execution_failed, .message = "Metal could not create a blit encoder"});
    }
    for (auto fence : context.wait_fences) {
        [encoder waitForFence:(__bridge id<MTLFence>)fence];
    }
    auto status = std::visit(
        [&](const auto &command) -> std::expected<void, Error> {
            using T = std::decay_t<decltype(command)>;
            auto allocation_error = [] {
                return std::unexpected(
                    Error{.code = ErrorCode::execution_failed, .message = "Metal staging allocation failed"});
            };
            if constexpr (std::same_as<T, rhi::BufferCopyCommand>) {
                const auto size = command.count * command.source->element_size;
                if (size &&
                    (command.source != command.target || command.source_offset != command.target_offset)) {
                    [encoder copyFromBuffer:native_buffer(*command.source)
                               sourceOffset:command.source_offset * command.source->element_size
                                   toBuffer:native_buffer(*command.target)
                          destinationOffset:command.target_offset * command.target->element_size
                                       size:size];
                }
            } else if constexpr (std::same_as<T, rhi::BufferUploadCommand>) {
                if (!command.data.empty()) {
                    auto staging = [_device newBufferWithBytes:command.data.data()
                                                        length:command.data.size()
                                                       options:MTLResourceStorageModeShared];
                    if (staging == nil) {
                        return allocation_error();
                    }
                    [encoder copyFromBuffer:staging
                               sourceOffset:0
                                   toBuffer:native_buffer(*command.target)
                          destinationOffset:command.offset
                                       size:command.data.size()];
                }
            } else if constexpr (std::same_as<T, rhi::BufferDownloadCommand>) {
                if (!command.result->bytes.empty()) {
                    auto staging = [_device newBufferWithLength:command.result->bytes.size()
                                                        options:MTLResourceStorageModeShared];
                    if (staging == nil) {
                        return allocation_error();
                    }
                    [encoder copyFromBuffer:native_buffer(*command.source)
                               sourceOffset:command.offset
                                   toBuffer:staging
                          destinationOffset:0
                                       size:command.result->bytes.size()];
                    readbacks.push_back({command.result, staging});
                }
            } else if constexpr (std::same_as<T, rhi::TextureUploadCommand> ||
                                 std::same_as<T, rhi::TextureDownloadCommand>) {
                const auto &texture = [&]() -> const std::shared_ptr<rhi::TextureState> & {
                    if constexpr (std::same_as<T, rhi::TextureUploadCommand>) {
                        return command.target;
                    } else {
                        return command.source;
                    }
                }();
                const auto width = texture->level_width(command.level), height = texture->level_height(command.level);
                const auto tight = static_cast<std::size_t>(width) * sizeof(float4);
                if (!tight || !height) {
                    return {};
                }
                const auto row = (tight + 255u) & ~std::size_t{255u};
                auto staging = [_device newBufferWithLength:row * height
                                                    options:MTLResourceStorageModeShared];
                if (staging == nil) {
                    return allocation_error();
                }
                const auto extent = MTLSizeMake(width, height, 1);
                if constexpr (std::same_as<T, rhi::TextureUploadCommand>) {
                    for (std::size_t y = 0; y < height; ++y) {
                        std::memcpy(static_cast<std::byte *>(staging.contents) + y * row,
                                    command.data.data() + y * tight, tight);
                    }
                    [encoder copyFromBuffer:staging
                               sourceOffset:0
                          sourceBytesPerRow:row
                        sourceBytesPerImage:row * height
                                 sourceSize:extent
                                  toTexture:native_texture(*texture)
                           destinationSlice:0
                           destinationLevel:command.level
                          destinationOrigin:MTLOriginMake(0, 0, 0)];
                } else {
                    [encoder copyFromTexture:native_texture(*texture)
                                     sourceSlice:0
                                     sourceLevel:command.level
                                    sourceOrigin:MTLOriginMake(0, 0, 0)
                                      sourceSize:extent
                                        toBuffer:staging
                               destinationOffset:0
                          destinationBytesPerRow:row
                        destinationBytesPerImage:row * height];
                    readbacks.push_back({command.result, staging, row, tight, height});
                }
            }
            return {};
        },
        recorded);
    if (context.signal_fence) {
        [encoder updateFence:(__bridge id<MTLFence>)context.signal_fence];
    }
    [encoder endEncoding];
    return status;
}

} // namespace runes::metal::detail
