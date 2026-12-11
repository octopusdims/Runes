#pragma once

#include "metal_common.hpp"
#include <runes/codegen/binding_layout.hpp>
#include <runes/runtime/rhi/pipeline.hpp>
#include <runes/runtime/rhi/resource.hpp>
#include <runes/runtime/rhi/completion.hpp>
#include <map>
#include <mutex>

namespace runes::metal::detail {

#ifdef RUNES_ENABLE_NATIVE_INTEROP
// Applies only while invoking a native compute-encoding callback. Ordinary
// completion callbacks must remain free to submit follow-up work.
[[nodiscard]] bool native_interop_callback_running() noexcept;
#endif

class MetalPipeline final : public rhi::PipelineImpl {
  public:
    using rhi::PipelineImpl::PipelineImpl;

    codegen::BindingLayout binding_layout;
    bool grouped_ray_queries{};
    __strong id<MTLLibrary> library{nil};
    __strong id<MTLFunction> argument_function{nil};
    __strong id<MTLComputePipelineState> state{nil};
    CompileOptions compile_options;
    // Variants retain only their device, not the original pipeline. Each
    // pipeline owns its immutable variants until its last dispatch completes.
    std::mutex alias_mutex;
    std::map<std::vector<std::uint32_t>, std::shared_ptr<MetalPipeline>> alias_variants;
};

class MetalBuffer final : public rhi::BufferState {
  public:
#ifdef RUNES_ENABLE_NATIVE_INTEROP
    // Declared before handle so the Metal object is released before its
    // optional allocator owner when the imported state is destroyed.
    std::shared_ptr<void> allocation_owner;
    bool interop_automatic_heap{false};
#endif
    __strong id<MTLBuffer> handle{nil};
    void *native_handle() const noexcept override { return is_immutable() ? nullptr : (__bridge void *)handle; }
};

class MetalTexture final : public rhi::TextureState {
  public:
    __strong id<MTLTexture> handle{nil};
    void *native_handle() const noexcept override { return (__bridge void *)handle; }
};

class MetalSampler final : public rhi::SamplerState {
  public:
    __strong id<MTLSamplerState> handle{nil};
    void *native_handle() const noexcept override { return (__bridge void *)handle; }
};

class MetalCompletion : public rhi::Completion {
  public:
#ifdef RUNES_ENABLE_NATIVE_INTEROP
    std::shared_ptr<rhi::DeviceImpl> interop_device;
    std::shared_ptr<void> external_owner;
#endif
    __strong id<MTLSharedEvent> event{nil};
    std::uint64_t value{0};
};

inline id<MTLBuffer> native_buffer(const rhi::BufferState &state) {
    // Internal encoders may read immutable storage after Runtime validation.
    // The public native_handle() intentionally never exposes that allocation.
    const auto *buffer = dynamic_cast<const MetalBuffer *>(&state);
    return buffer ? buffer->handle : nil;
}
inline id<MTLTexture> native_texture(const rhi::TextureState &state) {
    return (__bridge id<MTLTexture>)state.native_handle();
}

} // namespace runes::metal::detail
