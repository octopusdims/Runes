#import <AppKit/AppKit.h>
#import <Metal/Metal.h>
#import <QuartzCore/CAMetalLayer.h>

#include <runes/graphics.hpp>
#include <runes/backends/metal.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

using namespace runes;
using namespace runes::graphics;

@interface RunesWindowDelegate : NSObject <NSWindowDelegate>
@end
@implementation RunesWindowDelegate
- (void)windowWillClose:(NSNotification *)notification {
    (void)notification;
    [NSApp terminate:nil];
}
@end

namespace {

struct Vertex {
    float2 position;
    float4 color;
};
using VIn = StageIO<Attribute<"position", float2, 0u>,
                    Attribute<"color", float4, 1u>>;
using VOut = StageIO<Position, Varying<"color", float4, 0u>>;
using FIn = StageIO<Varying<"color", float4, 0u>>;
using FOut = StageIO<Color<0u, float4>>;

std::expected<std::vector<float4>, Error> render_triangle(std::uint32_t size) {
    auto vertex = make_vertex_shader<VIn, VOut>(
        [](VertexInput<VIn> input, VertexOutput<VOut> output) {
            const auto p = input.get<0u>();
            output.position(dsl::make_float4(dsl::extract<0u>(p),
                                             dsl::extract<1u>(p), 0.0f, 1.0f));
            output.set<0u>(input.get<1u>());
        });
    auto fragment = make_fragment_shader<FIn, FOut>(
        [](FragmentInput<FIn> input, FragmentOutput<FOut> output) {
            output.color(input.get<0u>());
        });
    auto compute = metal::create_device();
    if (!compute) return std::unexpected(compute.error());
    auto maybe_device = graphics::create_device(*compute);
    if (!maybe_device) { return std::unexpected(maybe_device.error()); }
    auto graphics_device = std::move(*maybe_device);
    VertexLayout layout{sizeof(Vertex)};
    layout.attribute<float2>(0u, offsetof(Vertex, position))
          .attribute<float4>(1u, offsetof(Vertex, color));
    auto pipeline = graphics_device.compile<Vertex>(vertex, fragment, layout);
    if (!pipeline) { return std::unexpected(pipeline.error()); }
    const std::array<Vertex, 3> vertices{
        Vertex{{-0.8f, -0.8f}, {1, 0, 0, 1}},
        Vertex{{ 0.8f, -0.8f}, {0, 1, 0, 1}},
        Vertex{{ 0.0f,  0.8f}, {0, 0, 1, 1}},
    };
    const std::array<std::uint16_t, 3> indices{0u, 1u, 2u};
    auto vb = graphics_device.create_vertex_buffer<Vertex>(std::span{vertices});
    auto ib = graphics_device.create_index_buffer<std::uint16_t>(std::span{indices});
    auto target = graphics_device.create_render_target(size, size);
    RenderEncoder encoder;
    if (auto result = encoder.begin_pass(target); !result) {
        return std::unexpected(result.error());
    }
    if (auto result = encoder.draw_indexed(pipeline->bind(vb, ib), 3u); !result) {
        return std::unexpected(result.error());
    }
    if (auto result = encoder.end_pass(); !result) {
        return std::unexpected(result.error());
    }
    auto submission = graphics_device.submit(std::move(encoder));
    if (!submission) { return std::unexpected(submission.error()); }
    if (auto result = submission->wait(); !result) {
        return std::unexpected(result.error());
    }
    return target.download();
}

} // namespace

int main() {
    constexpr std::uint32_t size = 512u;
    auto pixels = render_triangle(size);
    if (!pixels) { return 1; }

    [NSApplication sharedApplication];
    [NSApp setActivationPolicy:NSApplicationActivationPolicyRegular];
    auto window = [[NSWindow alloc]
        initWithContentRect:NSMakeRect(0, 0, size, size)
                  styleMask:NSWindowStyleMaskTitled | NSWindowStyleMaskClosable |
                            NSWindowStyleMaskMiniaturizable
                    backing:NSBackingStoreBuffered
                      defer:NO];
    window.title = @"Runes CAMetalLayer triangle";
    auto delegate = [[RunesWindowDelegate alloc] init];
    window.delegate = delegate;

    id<MTLDevice> metal_device = MTLCreateSystemDefaultDevice();
    id<MTLCommandQueue> queue = [metal_device newCommandQueue];
    auto layer = [CAMetalLayer layer];
    layer.device = metal_device;
    layer.pixelFormat = MTLPixelFormatBGRA8Unorm;
    layer.framebufferOnly = NO;
    layer.drawableSize = CGSizeMake(size, size);
    window.contentView.wantsLayer = YES;
    window.contentView.layer = layer;

    std::vector<std::uint8_t> bgra(static_cast<std::size_t>(size) * size * 4u);
    for (std::size_t i = 0; i < pixels->size(); ++i) {
        const auto byte = [&](std::size_t channel) {
            return static_cast<std::uint8_t>(
                std::clamp((*pixels)[i][channel], 0.0f, 1.0f) * 255.0f);
        };
        bgra[i * 4u + 0u] = byte(2u);
        bgra[i * 4u + 1u] = byte(1u);
        bgra[i * 4u + 2u] = byte(0u);
        bgra[i * 4u + 3u] = byte(3u);
    }
    id<CAMetalDrawable> drawable = [layer nextDrawable];
    id<MTLBuffer> staging = [metal_device newBufferWithBytes:bgra.data()
                                                      length:bgra.size()
                                                     options:MTLResourceStorageModeShared];
    id<MTLCommandBuffer> command = [queue commandBuffer];
    id<MTLBlitCommandEncoder> blit = [command blitCommandEncoder];
    [blit copyFromBuffer:staging
            sourceOffset:0
       sourceBytesPerRow:size * 4u
     sourceBytesPerImage:size * size * 4u
              sourceSize:MTLSizeMake(size, size, 1u)
               toTexture:drawable.texture
        destinationSlice:0
        destinationLevel:0
       destinationOrigin:MTLOriginMake(0, 0, 0)];
    [blit endEncoding];
    [command presentDrawable:drawable];
    [command commit];

    [window center];
    [window makeKeyAndOrderFront:nil];
    [NSApp activateIgnoringOtherApps:YES];
    [NSApp run];
    return 0;
}

