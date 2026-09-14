#include "metal_command_encoder.hpp"
#ifdef RUNES_BACKEND_RAYTRACING
#include "raytracing/resource.hpp"
#endif
#include <algorithm>
#include <cstring>

namespace runes::metal {

std::expected<void, Error> MetalCommandEncoder::encode(const detail::RecordedCommand &recorded,
                                                       const detail::NativeCommandContext &context,
                                                       std::vector<PendingReadback> &readbacks) {
    auto cb = (__bridge id<MTLCommandBuffer>)context.command_buffer;
    if (const auto *extension = std::get_if<std::shared_ptr<detail::ExtensionCommand>>(&recorded)) {
        return (*extension)->encode(context);
    }
    if (const auto *command = std::get_if<detail::DispatchCommand>(&recorded)) {
        auto pipeline = std::dynamic_pointer_cast<MetalPipeline>(command->pipeline);
        if (!pipeline || command->threadgroup.volume() > pipeline->state.maxTotalThreadsPerThreadgroup) {
            return std::unexpected(Error{.code = ErrorCode::invalid_binding,
                                         .message = "invalid Metal pipeline or threadgroup size"});
        }
        auto encoder = [cb computeCommandEncoder];
        if (encoder == nil) {
            return std::unexpected(Error{.code = ErrorCode::execution_failed,
                                         .message = "Metal could not create a compute encoder"});
        }
        for (auto fence : context.wait_fences) {
            [encoder waitForFence:(__bridge id<MTLFence>)fence];
        }
        [encoder setComputePipelineState:pipeline->state];
        for (std::size_t i = 0; i < command->bindings.size(); ++i) {
            const auto &binding = command->bindings[i];
            const auto slot = pipeline->binding_layout.parameters[i].slot;
            if (binding.buffer) {
                [encoder setBuffer:native_buffer(*binding.buffer) offset:0 atIndex:slot];
            } else if (binding.texture) {
                [encoder setTexture:native_texture(*binding.texture) atIndex:slot];
            } else if (binding.sampler) {
                [encoder setSamplerState:(__bridge id<MTLSamplerState>)binding.sampler->native_handle()
                                 atIndex:slot];
            } else if (binding.acceleration_structure) {
#ifdef RUNES_BACKEND_RAYTRACING
                auto accel = std::dynamic_pointer_cast<MetalAccelerationStructure>(binding.acceleration_structure);
                if (!accel || !accel->handle) {
                    [encoder endEncoding];
                    return std::unexpected(Error{.code = ErrorCode::invalid_binding,
                        .message = "invalid Metal acceleration structure binding"});
                }
                [encoder setAccelerationStructure:accel->handle atBufferIndex:slot];
                for (const auto &child : accel->children) {
                    [encoder useResource:(__bridge id<MTLAccelerationStructure>)child->native_handle()
                                   usage:MTLResourceUsageRead];
                }
#else
                [encoder endEncoding];
                return std::unexpected(Error{.code = ErrorCode::unsupported,
                    .message = "Metal ray tracing was not built"});
#endif
            }
        }
        // RunesParams begins with uint3, so Metal aligns the whole struct to 16 bytes.
        // Include tail padding even when the resource count is not a multiple of four.
        const auto param_words = 4 + std::max<std::size_t>(1, command->bindings.size());
        std::vector<std::uint32_t> params((param_words + 3) & ~std::size_t{3}, 0);
        params[0] = command->dispatch.x;
        params[1] = command->dispatch.y;
        params[2] = command->dispatch.z;
        for (std::size_t i = 0; i < command->bindings.size(); ++i) {
            if (command->bindings[i].buffer) {
                params[4 + i] = static_cast<std::uint32_t>(command->bindings[i].buffer->count);
            }
        }
        [encoder setBytes:params.data()
                   length:params.size() * sizeof(std::uint32_t)
                  atIndex:pipeline->binding_layout.metadata_buffer_slot];
        [encoder dispatchThreads:MTLSizeMake(command->dispatch.x, command->dispatch.y, command->dispatch.z)
            threadsPerThreadgroup:MTLSizeMake(command->threadgroup.x, command->threadgroup.y,
                                              command->threadgroup.z)];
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
            if constexpr (std::same_as<T, detail::BufferCopyCommand>) {
                const auto size = command.count * command.source->element_size;
                if (size &&
                    (command.source != command.target || command.source_offset != command.target_offset)) {
                    [encoder copyFromBuffer:native_buffer(*command.source)
                               sourceOffset:command.source_offset * command.source->element_size
                                   toBuffer:native_buffer(*command.target)
                          destinationOffset:command.target_offset * command.target->element_size
                                       size:size];
                }
            } else if constexpr (std::same_as<T, detail::BufferUploadCommand>) {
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
            } else if constexpr (std::same_as<T, detail::BufferDownloadCommand>) {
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
            } else if constexpr (std::same_as<T, detail::TextureUploadCommand> ||
                                 std::same_as<T, detail::TextureDownloadCommand>) {
                const auto &texture = [&]() -> const std::shared_ptr<detail::TextureState> & {
                    if constexpr (std::same_as<T, detail::TextureUploadCommand>) {
                        return command.target;
                    } else {
                        return command.source;
                    }
                }();
                const auto tight = static_cast<std::size_t>(texture->width) * sizeof(float4);
                if (!tight || !texture->height) {
                    return {};
                }
                const auto row = (tight + 255u) & ~std::size_t{255u};
                auto staging = [_device newBufferWithLength:row * texture->height
                                                    options:MTLResourceStorageModeShared];
                if (staging == nil) {
                    return allocation_error();
                }
                const auto extent = MTLSizeMake(texture->width, texture->height, 1);
                if constexpr (std::same_as<T, detail::TextureUploadCommand>) {
                    for (std::size_t y = 0; y < texture->height; ++y) {
                        std::memcpy(static_cast<std::byte *>(staging.contents) + y * row,
                                    command.data.data() + y * tight, tight);
                    }
                    [encoder copyFromBuffer:staging
                               sourceOffset:0
                          sourceBytesPerRow:row
                        sourceBytesPerImage:row * texture->height
                                 sourceSize:extent
                                  toTexture:native_texture(*texture)
                           destinationSlice:0
                           destinationLevel:0
                          destinationOrigin:MTLOriginMake(0, 0, 0)];
                } else {
                    [encoder copyFromTexture:native_texture(*texture)
                                     sourceSlice:0
                                     sourceLevel:0
                                    sourceOrigin:MTLOriginMake(0, 0, 0)
                                      sourceSize:extent
                                        toBuffer:staging
                               destinationOffset:0
                          destinationBytesPerRow:row
                        destinationBytesPerImage:row * texture->height];
                    readbacks.push_back({command.result, staging, row, tight, texture->height});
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

} // namespace runes::metal
