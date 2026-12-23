#include "metal_device.hpp"
#include <algorithm>
#include <cstring>

namespace runes::metal::detail {

std::shared_ptr<rhi::BufferState> MetalDevice::create_buffer(rhi::BufferDesc desc) {
    @autoreleasepool {
        if (desc.element_size && std::max<std::size_t>(1, desc.count) > _device.maxBufferLength / desc.element_size) {
            throw std::length_error{"buffer exceeds the Metal device allocation limit"};
        }
        auto state = std::make_shared<MetalBuffer>();
        rhi::initialize_resource(*state, desc, shared_from_this());
        // Metal validates the pointee size even when the shader's logical count is zero.
        // Keep that count unchanged, but provide storage for one complete element.
        const auto allocation = std::max<std::size_t>({1, desc.element_size, state->size_bytes()});
        state->handle = [_device newBufferWithLength:allocation
                                             options:MTLResourceStorageModeShared];
        if (state->handle == nil) {
            throw std::runtime_error{"Metal buffer allocation failed"};
        }
        if (desc.initialization == BufferInitialization::zero)
            std::memset(state->handle.contents, 0, state->handle.length);
        return state;
    }
}

std::shared_ptr<rhi::TextureState> MetalDevice::create_texture(rhi::TextureDesc desc) {
    @autoreleasepool {
        auto state = std::make_shared<MetalTexture>();
        rhi::initialize_resource(*state, desc, shared_from_this());
        if (desc.width == 0 || desc.height == 0) {
            return state;
        }
        auto descriptor =
            [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:desc.format == rhi::TextureFormat::rgba32float
                                                                         ? MTLPixelFormatRGBA32Float
                                                                         : MTLPixelFormatDepth32Float
                                                               width:desc.width
                                                              height:desc.height
                                                           mipmapped:NO];
        descriptor.mipmapLevelCount = desc.mip_count;
        descriptor.storageMode = MTLStorageModePrivate;
        descriptor.usage = desc.format == rhi::TextureFormat::rgba32float
                               ? MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite | MTLTextureUsageRenderTarget
                               : MTLTextureUsageRenderTarget;
        state->handle = [_device newTextureWithDescriptor:descriptor];
        if (state->handle == nil) {
            throw std::runtime_error{"Metal texture allocation failed"};
        }
        if (desc.format == rhi::TextureFormat::rgba32float) {
            std::vector<std::byte> zero;
            for (std::uint32_t level = 0; level < desc.mip_count; ++level) {
                zero.resize(state->size_bytes(level));
                if (auto result = rhi::upload_texture(state, zero, level); !result)
                    throw std::runtime_error{result.error().describe()};
            }
        }
        return state;
    }
}

std::shared_ptr<rhi::SamplerState> MetalDevice::create_sampler(rhi::Filter filter, rhi::AddressMode u,
                                                               rhi::AddressMode v) {
    return create_mip_sampler(filter, u, v, rhi::Filter::nearest);
}
std::shared_ptr<rhi::SamplerState> MetalDevice::create_mip_sampler(rhi::Filter filter, rhi::AddressMode u,
                                                               rhi::AddressMode v, rhi::Filter mip) {
    @autoreleasepool {
        auto state = std::make_shared<MetalSampler>();
        rhi::initialize_resource(*state, filter, u, v, shared_from_this());
        auto desc = [[MTLSamplerDescriptor alloc] init];
        desc.minFilter = desc.magFilter =
            filter == rhi::Filter::linear ? MTLSamplerMinMagFilterLinear : MTLSamplerMinMagFilterNearest;
        state->mip_filter = mip;
        desc.mipFilter = mip == rhi::Filter::linear ? MTLSamplerMipFilterLinear : MTLSamplerMipFilterNearest;
        desc.supportArgumentBuffers = YES;
        desc.sAddressMode =
            u == rhi::AddressMode::repeat ? MTLSamplerAddressModeRepeat : MTLSamplerAddressModeClampToEdge;
        desc.tAddressMode =
            v == rhi::AddressMode::repeat ? MTLSamplerAddressModeRepeat : MTLSamplerAddressModeClampToEdge;
        state->handle = [_device newSamplerStateWithDescriptor:desc];
        if (state->handle == nil) {
            throw std::runtime_error{"Metal sampler allocation failed"};
        }
        return state;
    }
}

} // namespace runes::metal::detail
