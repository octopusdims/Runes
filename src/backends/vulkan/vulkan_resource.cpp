#define VMA_IMPLEMENTATION
#define VMA_STATIC_VULKAN_FUNCTIONS 0
#define VMA_DYNAMIC_VULKAN_FUNCTIONS 1
#include "vulkan_device.hpp"
#include "vulkan_resource.hpp"
#include "vulkan_submission.hpp"
#include <algorithm>
#include <cstring>
#include <limits>

namespace runes::vulkan::detail {
VulkanBuffer::~VulkanBuffer() {
    if (buffer && owns_native)
        vmaDestroyBuffer(native->allocator, buffer, allocation);
}
VulkanTexture::~VulkanTexture() {
    if (sampled_view) native->vk.vkDestroyImageView(native->device, sampled_view, nullptr);
    if (view)
        native->vk.vkDestroyImageView(native->device, view, nullptr);
    if (allocation)
        vmaDestroyImage(native->allocator, image, allocation);
}
VulkanSampler::~VulkanSampler() {
    if (sampler)
        native->vk.vkDestroySampler(native->device, sampler, nullptr);
}
Timeline::~Timeline() {
    if (semaphore && owns_native)
        native->vk.vkDestroySemaphore(native->device, semaphore, nullptr);
}

std::shared_ptr<VulkanBuffer> allocate_buffer(std::shared_ptr<NativeDevice> native, std::size_t size,
                                              bool host, VkBufferUsageFlags extra_usage) {
    if (size > std::numeric_limits<std::size_t>::max() - 3)
        throw Failure{error("buffer size overflows", ErrorCode::invalid_binding)};
    auto b = std::make_shared<VulkanBuffer>();
    b->native = std::move(native);
    b->allocation_size = std::max<std::size_t>(4, (size + 3) & ~std::size_t{3});
    VkBufferCreateInfo create{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    create.size = b->allocation_size;
    create.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                   VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT | extra_usage;
    VmaAllocationCreateInfo alloc{};
    alloc.usage = host ? VMA_MEMORY_USAGE_AUTO_PREFER_HOST : VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
    if (host)
        alloc.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
    VmaAllocationInfo info{};
    check(vmaCreateBuffer(b->native->allocator, &create, &alloc, &b->buffer, &b->allocation, &info),
          "allocate buffer");
    b->mapped = info.pMappedData;
    return b;
}
std::shared_ptr<VulkanTexture> allocate_texture(std::shared_ptr<NativeDevice> native, rhi::TextureDesc desc) {
    auto t = std::make_shared<VulkanTexture>();
    t->native = std::move(native);
    rhi::initialize_resource(*t, desc);
    t->vk_format =
        desc.format == rhi::TextureFormat::rgba32float ? VK_FORMAT_R32G32B32A32_SFLOAT : VK_FORMAT_D32_SFLOAT;
    t->aspect = desc.format == rhi::TextureFormat::rgba32float ? VK_IMAGE_ASPECT_COLOR_BIT : VK_IMAGE_ASPECT_DEPTH_BIT;
    if (!desc.width || !desc.height)
        return t;
    if (desc.width > t->native->properties.limits.maxImageDimension2D ||
        desc.height > t->native->properties.limits.maxImageDimension2D)
        throw Failure{error("texture exceeds Vulkan image limits", ErrorCode::invalid_binding)};
    VkFormatProperties format{};
    t->native->instance_api.vkGetPhysicalDeviceFormatProperties(t->native->physical, t->vk_format, &format);
    VkFormatFeatureFlags required = desc.format == rhi::TextureFormat::rgba32float
                                        ? VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT |
                                              VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT
                                        : VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT;
    if ((format.optimalTilingFeatures & required) != required)
        throw Failure{
            error("required Vulkan texture format features are unavailable", ErrorCode::unsupported)};
    VkImageCreateInfo create{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    create.imageType = VK_IMAGE_TYPE_2D;
    create.format = t->vk_format;
    create.extent = {desc.width, desc.height, 1};
    create.mipLevels = desc.mip_count;
    create.arrayLayers = 1;
    create.samples = VK_SAMPLE_COUNT_1_BIT;
    create.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                   (desc.format == rhi::TextureFormat::rgba32float
                        ? VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT
                        : VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT);
    VmaAllocationCreateInfo alloc{};
    alloc.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
    check(vmaCreateImage(t->native->allocator, &create, &alloc, &t->image, &t->allocation, nullptr),
          "allocate image");
    VkImageViewCreateInfo view{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    view.image = t->image;
    view.viewType = VK_IMAGE_VIEW_TYPE_2D;
    view.format = t->vk_format;
    view.subresourceRange = {t->aspect, 0, 1, 0, 1};
    check(t->native->vk.vkCreateImageView(t->native->device, &view, nullptr, &t->view), "create image view");
    if (desc.mip_count > 1) {
        view.subresourceRange.levelCount = desc.mip_count;
        check(t->native->vk.vkCreateImageView(t->native->device, &view, nullptr, &t->sampled_view),
              "create sampled mip chain view");
    }
    return t;
}
std::shared_ptr<rhi::BufferState> VulkanDevice::create_buffer(rhi::BufferDesc d) {
    if (d.element_size && d.count > native->properties.limits.maxStorageBufferRange / d.element_size)
        throw std::length_error{"buffer exceeds Vulkan storage buffer range"};
    VkBufferUsageFlags extra = 0;
    if (d.usage == BufferUsage::acceleration_build_input && native->ray_tracing)
        extra = VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR |
                VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    auto b = allocate_buffer(native, d.element_size * d.count, false, extra);
    rhi::initialize_resource(*b, d, shared_from_this());
    if (d.initialization == BufferInitialization::zero) {
        std::vector<std::byte> zeros(b->size_bytes());
        if (!zeros.empty())
            if (auto r = rhi::upload_buffer(b, zeros); !r) throw Failure{r.error()};
    }
    return b;
}
std::shared_ptr<rhi::TextureState> VulkanDevice::create_texture(rhi::TextureDesc d) {
    auto t = allocate_texture(native, d);
    rhi::initialize_resource(*t, d, shared_from_this());
    if (d.width && d.height && d.format == rhi::TextureFormat::rgba32float) {
        std::vector<std::byte> zeros;
        for (std::uint32_t level = 0; level < d.mip_count; ++level) {
            zeros.resize(t->size_bytes(level));
            if (auto r = rhi::upload_texture(t, zeros, level); !r) throw Failure{r.error()};
        }
    }
    return t;
}
std::shared_ptr<rhi::SamplerState> VulkanDevice::create_sampler(rhi::Filter f, rhi::AddressMode u, rhi::AddressMode v) {
    return create_mip_sampler(f, u, v, rhi::Filter::nearest);
}
std::shared_ptr<rhi::SamplerState> VulkanDevice::create_mip_sampler(rhi::Filter f, rhi::AddressMode u, rhi::AddressMode v, rhi::Filter mip) {
    if ((f == rhi::Filter::linear || mip == rhi::Filter::linear) && !native->linear_filter)
        throw Failure{error("RGBA32F linear filtering is unsupported", ErrorCode::unsupported)};
    auto s = std::make_shared<VulkanSampler>();
    s->native = native;
    rhi::initialize_resource(*s, f, u, v, shared_from_this());
    VkSamplerCreateInfo create{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    s->mip_filter = mip;
    create.mipmapMode = mip == rhi::Filter::linear ? VK_SAMPLER_MIPMAP_MODE_LINEAR : VK_SAMPLER_MIPMAP_MODE_NEAREST;
    create.maxLod = VK_LOD_CLAMP_NONE;
    create.magFilter = create.minFilter = f == rhi::Filter::linear ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
    create.addressModeU =
        u == rhi::AddressMode::repeat ? VK_SAMPLER_ADDRESS_MODE_REPEAT : VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    create.addressModeV =
        v == rhi::AddressMode::repeat ? VK_SAMPLER_ADDRESS_MODE_REPEAT : VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    create.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    check(native->vk.vkCreateSampler(native->device, &create, nullptr, &s->sampler), "create sampler");
    return s;
}
} // namespace runes::vulkan::detail
