#include "metal_device.hpp"
#include <algorithm>
#include <cstring>

namespace runes::metal {

std::shared_ptr<detail::BufferState> MetalDevice::create_buffer(detail::BufferDesc desc) {
    @autoreleasepool {
        if (desc.element_size && desc.count > _device.maxBufferLength / desc.element_size) {
            throw std::length_error{"buffer exceeds the Metal device allocation limit"};
        }
        auto state = std::make_shared<MetalBuffer>();
        state->owner = shared_from_this();
        state->device_id = device_id();
        state->type = desc.type;
        state->element_size = desc.element_size;
        state->count = desc.count;
        state->usage = desc.usage;
        state->handle = [_device newBufferWithLength:std::max<std::size_t>(1, state->size_bytes())
                                             options:MTLResourceStorageModeShared];
        if (state->handle == nil) {
            throw std::runtime_error{"Metal buffer allocation failed"};
        }
        std::memset(state->handle.contents, 0, state->handle.length);
        return state;
    }
}

std::shared_ptr<detail::TextureState> MetalDevice::create_texture(detail::TextureDesc desc) {
    @autoreleasepool {
        auto state = std::make_shared<MetalTexture>();
        state->owner = shared_from_this();
        state->device_id = device_id();
        state->type = ir::type_of<float4>();
        state->width = desc.width;
        state->height = desc.height;
        state->format = desc.format;
        if (desc.width == 0 || desc.height == 0) {
            return state;
        }
        auto descriptor = [MTLTextureDescriptor
            texture2DDescriptorWithPixelFormat:desc.format == detail::TextureFormat::rgba32float
                                                   ? MTLPixelFormatRGBA32Float
                                                   : MTLPixelFormatDepth32Float
                                         width:desc.width
                                        height:desc.height
                                     mipmapped:NO];
        descriptor.storageMode = MTLStorageModePrivate;
        descriptor.usage =
            desc.format == detail::TextureFormat::rgba32float
                ? MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite | MTLTextureUsageRenderTarget
                : MTLTextureUsageRenderTarget;
        state->handle = [_device newTextureWithDescriptor:descriptor];
        if (state->handle == nil) {
            throw std::runtime_error{"Metal texture allocation failed"};
        }
        if (desc.format == detail::TextureFormat::rgba32float) {
            std::vector<std::byte> zero(state->size_bytes());
            if (auto result = detail::upload_texture(state, zero); !result) {
                throw std::runtime_error{result.error().describe()};
            }
        }
        return state;
    }
}

std::shared_ptr<detail::SamplerState>
MetalDevice::create_sampler(detail::Filter filter, detail::AddressMode u, detail::AddressMode v) {
    @autoreleasepool {
        auto state = std::make_shared<MetalSampler>();
        state->owner = shared_from_this();
        state->device_id = device_id();
        state->filter = filter;
        state->address_u = u;
        state->address_v = v;
        auto desc = [[MTLSamplerDescriptor alloc] init];
        desc.minFilter = desc.magFilter =
            filter == detail::Filter::linear ? MTLSamplerMinMagFilterLinear : MTLSamplerMinMagFilterNearest;
        desc.mipFilter = MTLSamplerMipFilterNotMipmapped;
        desc.sAddressMode =
            u == detail::AddressMode::repeat ? MTLSamplerAddressModeRepeat : MTLSamplerAddressModeClampToEdge;
        desc.tAddressMode =
            v == detail::AddressMode::repeat ? MTLSamplerAddressModeRepeat : MTLSamplerAddressModeClampToEdge;
        state->handle = [_device newSamplerStateWithDescriptor:desc];
        if (state->handle == nil) {
            throw std::runtime_error{"Metal sampler allocation failed"};
        }
        return state;
    }
}

} // namespace runes::metal
