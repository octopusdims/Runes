#pragma once

#include "metal_common.hpp"
#include <runes/codegen/binding_layout.hpp>
#include <runes/runtime/device_info.hpp>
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

struct MetalProgram {
    std::string source;
    bool native_tile_matmul{};
    codegen::BindingLayout binding_layout;
    bool grouped_ray_queries{};
    __strong id<MTLLibrary> library{nil};
    __strong id<MTLFunction> argument_function{nil};
    __strong id<MTLComputePipelineState> state{nil};
    std::vector<std::uint32_t> alias_candidates;
};

class MetalPipeline final : public rhi::PipelineImpl {
  public:
    using rhi::PipelineImpl::PipelineImpl;
    std::shared_ptr<MetalProgram> program;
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

// A descriptor array consumes one ID per texture in the stage argument buffer.
// Compute additionally packs its ordinary textures into that same buffer.
inline std::expected<void, Error> validate_texture_tables(const ir::Function &function, TextureTableFeatures features) {
    std::uint64_t entries = 0;
    std::uint32_t ordinary = 0;
    for (const auto &parameter : function.parameters) {
        entries += parameter.texture_count;
        if (parameter.kind == ParameterKind::texture && !parameter.texture_count) ++ordinary;
    }
    if (!entries) return {};
    if (!features.enabled)
        return std::unexpected(Error{.code = ErrorCode::unsupported, .message = "Metal texture tables require Tier 2 argument buffers"});
    if (function.entry == EntryKind::compute) entries += ordinary;
    if (entries > features.max_count)
        return std::unexpected(Error{.code = ErrorCode::unsupported, .message = "Metal stage texture table limit exceeded"});
    return {};
}

template <typename Use>
std::expected<void, Error> encode_texture_table(id<MTLArgumentEncoder> arguments, std::uint32_t slot,
                                               std::uint32_t count, const rhi::TextureState &state, Use use) {
    if (arguments == nil || state.table.size() != count)
        return std::unexpected(Error{.code = ErrorCode::invalid_binding, .message = "Metal texture table length mismatch"});
    MTLResourceUsage usage = MTLResourceUsageRead;
    if (@available(macOS 13.0, *)) {
        // Sampling is covered by read usage.
    } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        usage |= MTLResourceUsageSample;
#pragma clang diagnostic pop
    }
    for (const auto &entry : state.table) {
        id<MTLTexture> image = entry ? native_texture(*entry) : nil;
        if (image == nil)
            return std::unexpected(Error{.code = ErrorCode::invalid_binding, .message = "Invalid Metal texture table entry"});
        [arguments setTexture:image atIndex:slot++];
        use(image, usage);
    }
    return {};
}

} // namespace runes::metal::detail
