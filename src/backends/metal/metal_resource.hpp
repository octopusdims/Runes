#pragma once

#include "metal_common.hpp"
#include <runes/codegen/binding_layout.hpp>
#include <runes/runtime/rhi/pipeline.hpp>
#include <runes/runtime/rhi/resource.hpp>
#include <runes/runtime/rhi/completion.hpp>

namespace runes::metal {

class MetalPipeline final : public detail::PipelineImpl {
  public:
    codegen::BindingLayout binding_layout;
    __strong id<MTLLibrary> library{nil};
    __strong id<MTLFunction> argument_function{nil};
    __strong id<MTLComputePipelineState> state{nil};
};

class MetalBuffer final : public detail::BufferState {
  public:
    __strong id<MTLBuffer> handle{nil};
    void *native_handle() const noexcept override { return (__bridge void *)handle; }
};

class MetalTexture final : public detail::TextureState {
  public:
    __strong id<MTLTexture> handle{nil};
    void *native_handle() const noexcept override { return (__bridge void *)handle; }
};

class MetalSampler final : public detail::SamplerState {
  public:
    __strong id<MTLSamplerState> handle{nil};
    void *native_handle() const noexcept override { return (__bridge void *)handle; }
};

class MetalCompletion final : public detail::Completion {
  public:
    __strong id<MTLSharedEvent> event{nil};
    std::uint64_t value{0};
};

inline id<MTLBuffer> native_buffer(const detail::BufferState &state) {
    return (__bridge id<MTLBuffer>)state.native_handle();
}
inline id<MTLTexture> native_texture(const detail::TextureState &state) {
    return (__bridge id<MTLTexture>)state.native_handle();
}

} // namespace runes::metal
