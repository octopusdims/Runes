#include "metal_device.hpp"
#include "metal_compile_options.hpp"

#import <AppKit/AppKit.h>
#import <QuartzCore/CAMetalLayer.h>

namespace runes::metal {
namespace {

Error invalid(std::string message) { return Error{.code = ErrorCode::invalid_binding, .message = std::move(message)}; }

std::expected<id<MTLRenderPipelineState>, Error> make_present_pipeline(id<MTLDevice> device) {
    // Backend-owned display conversion only; application kernels still use the Runes IR.
    NSString *source = @R"(
        #include <metal_stdlib>
        using namespace metal;
        struct ScreenVertex { float4 position [[position]]; float2 uv; };
        vertex ScreenVertex screen_vertex(uint id [[vertex_id]]) {
            float2 p = float2((id << 1u) & 2u, id & 2u);
            return {float4(p * 2.0 - 1.0, 0.0, 1.0), float2(p.x, 1.0 - p.y)};
        }
        fragment float4 screen_fragment(ScreenVertex in [[stage_in]], texture2d<float> image [[texture(0)]]) {
            constexpr sampler s(coord::normalized, address::clamp_to_edge, filter::linear);
            return image.sample(s, in.uv);
        }
    )";
    NSError *error = nil;
    auto compile_options = [[MTLCompileOptions alloc] init];
    configure_math_options(compile_options);
    auto library = [device newLibraryWithSource:source options:compile_options error:&error];
    if (!library) {
        return std::unexpected(Error{.code = ErrorCode::compilation_failed,
                                     .message = "Metal presentation shader: " + from_ns(error.localizedDescription)});
    }
    auto descriptor = [[MTLRenderPipelineDescriptor alloc] init];
    descriptor.vertexFunction = [library newFunctionWithName:@"screen_vertex"];
    descriptor.fragmentFunction = [library newFunctionWithName:@"screen_fragment"];
    descriptor.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
    auto pipeline = [device newRenderPipelineStateWithDescriptor:descriptor error:&error];
    if (!pipeline) {
        return std::unexpected(Error{.code = ErrorCode::compilation_failed,
                                     .message = "Metal presentation pipeline: " + from_ns(error.localizedDescription)});
    }
    return pipeline;
}

class MetalPresentCommand final : public detail::ExtensionCommand {
    std::shared_ptr<detail::SwapchainImpl> _swapchain;
    std::shared_ptr<detail::TextureState> _image;
    __strong id<CAMetalDrawable> _drawable;
    __strong id<MTLRenderPipelineState> _pipeline;

  public:
    MetalPresentCommand(std::shared_ptr<detail::SwapchainImpl> swapchain, std::shared_ptr<detail::TextureState> image,
                        id<CAMetalDrawable> drawable, id<MTLRenderPipelineState> pipeline)
        : _swapchain{std::move(swapchain)}, _image{std::move(image)}, _drawable{drawable}, _pipeline{pipeline} {}
    std::vector<detail::ResourceUsage> resource_usages() const override {
        return {{_image, runes::ResourceAccess::read, detail::PipelineStage::graphics},
                {_swapchain, runes::ResourceAccess::write, detail::PipelineStage::graphics}};
    }
    std::expected<void, Error> validate(DeviceId device) const override {
        if (_swapchain->device_id != device || _image->device_id != device) {
            return std::unexpected(invalid("presentation resources belong to another device"));
        }
        return {};
    }
    std::expected<void, Error> encode(const detail::NativeCommandContext &context) const override {
        if (context.backend != detail::BackendKind::metal || context.device_id != _swapchain->device_id) {
            return std::unexpected(invalid("Metal presentation requires its owning device"));
        }
        auto buffer = (__bridge id<MTLCommandBuffer>)context.command_buffer;
        auto pass = [MTLRenderPassDescriptor renderPassDescriptor];
        pass.colorAttachments[0].texture = _drawable.texture;
        pass.colorAttachments[0].loadAction = MTLLoadActionDontCare;
        pass.colorAttachments[0].storeAction = MTLStoreActionStore;
        auto encoder = [buffer renderCommandEncoderWithDescriptor:pass];
        if (!encoder) {
            return std::unexpected(
                Error{.code = ErrorCode::execution_failed, .message = "Metal could not create a presentation encoder"});
        }
        for (auto fence : context.wait_fences) {
            [encoder waitForFence:(__bridge id<MTLFence>)fence beforeStages:MTLRenderStageFragment];
        }
        [encoder setRenderPipelineState:_pipeline];
        [encoder setFragmentTexture:native_texture(*_image) atIndex:0];
        [encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        if (context.signal_fence) {
            [encoder updateFence:(__bridge id<MTLFence>)context.signal_fence afterStages:MTLRenderStageFragment];
        }
        [encoder endEncoding];
        [buffer presentDrawable:_drawable];
        return {};
    }
};

class MetalSwapchain final : public detail::SwapchainImpl, public std::enable_shared_from_this<MetalSwapchain> {
    __weak NSView *_view;
    __strong CAMetalLayer *_layer;
    __strong CALayer *_previous_layer;
    bool _previous_wants_layer;
    __strong id<MTLRenderPipelineState> _pipeline;

  public:
    MetalSwapchain(NSView *view, CAMetalLayer *layer, id<MTLRenderPipelineState> pipeline)
        : _view{view}, _layer{layer}, _previous_layer{view.layer},
          _previous_wants_layer{static_cast<bool>(view.wantsLayer)}, _pipeline{pipeline} {}
    ~MetalSwapchain() override {
        // Last ownership may be released on a GPU callback thread. Never touch AppKit there.
        __weak NSView *weak_view = _view;
        auto layer = _layer;
        auto previous = _previous_layer;
        const auto wants_layer = _previous_wants_layer;
        auto detach = ^{
          NSView *view = weak_view;
          if (view && view.layer == layer) {
              view.layer = previous;
              view.wantsLayer = wants_layer;
          }
        };
        if ([NSThread isMainThread]) {
            detach();
        } else {
            dispatch_async(dispatch_get_main_queue(), detach);
        }
    }
    std::expected<void, Error> configure(SwapchainOptions next) override {
        if (![NSThread isMainThread]) {
            return std::unexpected(invalid("Metal swapchain configuration must run on the main thread"));
        }
        NSView *view = _view;
        if (!view) {
            return std::unexpected(invalid("swapchain view was destroyed"));
        }
        if (!next.width || !next.height || next.width > 16384 || next.height > 16384 || next.buffer_count < 2 ||
            next.buffer_count > 3) {
            return std::unexpected(invalid("Metal swapchain requires a 1..16384 extent and 2..3 buffers"));
        }
        if (view.layer && view.layer != _layer && view.layer != _previous_layer) {
            return std::unexpected(invalid("swapchain view is managed by another layer"));
        }
        // Do not write layer properties every frame; preserve unchanged drawable storage.
        const CGSize size = CGSizeMake(next.width, next.height);
        if (!CGSizeEqualToSize(_layer.drawableSize, size)) {
            _layer.drawableSize = size;
        }
        if (_layer.displaySyncEnabled != next.vsync) {
            _layer.displaySyncEnabled = next.vsync;
        }
        if (_layer.maximumDrawableCount != next.buffer_count) {
            _layer.maximumDrawableCount = next.buffer_count;
        }
        const auto scale = view.window ? view.window.backingScaleFactor : 1.0;
        if (_layer.contentsScale != scale) {
            _layer.contentsScale = scale;
        }
        if (!view.wantsLayer) {
            view.wantsLayer = YES;
        }
        if (view.layer != _layer) {
            view.layer = _layer;
        }
        options = next;
        return {};
    }
    std::expected<std::shared_ptr<detail::ExtensionCommand>, Error>
    prepare_present(std::shared_ptr<detail::TextureState> image) override {
        if (![NSThread isMainThread]) {
            return std::unexpected(invalid("Metal present recording must run on the main thread"));
        }
        NSView *view = _view;
        if (!view || view.layer != _layer) {
            return std::unexpected(invalid("swapchain view is no longer attached"));
        }
        @autoreleasepool {
            auto drawable = [_layer nextDrawable];
            if (!drawable) {
                return std::shared_ptr<detail::ExtensionCommand>{};
            }
            return std::make_shared<MetalPresentCommand>(shared_from_this(), std::move(image), drawable, _pipeline);
        }
    }
};
} // namespace

std::expected<std::shared_ptr<detail::SwapchainImpl>, Error> MetalDevice::create_swapchain(NativeSurface surface,
                                                                                           SwapchainOptions options) {
    if (surface.kind != SurfaceKind::cocoa_view) {
        return std::unexpected(Error{.code = ErrorCode::unsupported, .message = "Metal requires a Cocoa view surface"});
    }
    if (![NSThread isMainThread]) {
        return std::unexpected(invalid("Metal swapchain creation must run on the main thread"));
    }
    @autoreleasepool {
        auto view = (__bridge NSView *)surface.handle;
        if (!view || ![view isKindOfClass:[NSView class]]) {
            return std::unexpected(invalid("Cocoa surface handle must refer to an NSView"));
        }
        auto pipeline = make_present_pipeline(_device);
        if (!pipeline) {
            return std::unexpected(pipeline.error());
        }
        auto layer = [CAMetalLayer layer];
        layer.device = _device;
        layer.pixelFormat = MTLPixelFormatBGRA8Unorm;
        layer.framebufferOnly = YES;
        layer.allowsNextDrawableTimeout = YES;
        auto state = std::make_shared<MetalSwapchain>(view, layer, *pipeline);
        state->owner = shared_from_this();
        state->device_id = device_id();
        if (auto result = state->configure(options); !result) {
            return std::unexpected(result.error());
        }
        return state;
    }
}

} // namespace runes::metal
