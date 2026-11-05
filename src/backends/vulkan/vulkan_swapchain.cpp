#include "vulkan_device.hpp"
#include "vulkan_resource.hpp"
#include "vulkan_compiler.hpp"
#include "vulkan_submission.hpp"
#include "vulkan_command_encoder.hpp"
#include <runes/graphics/raster_shader.hpp>
#include <algorithm>

namespace runes::vulkan {
namespace {
struct Surface {
    std::shared_ptr<NativeDevice> native;
    VkSurfaceKHR handle{};
    ~Surface() {
        if (handle)
            native->instance_api.vkDestroySurfaceKHR(native->instance, handle, nullptr);
    }
};
struct Acquired {
    std::uint32_t index{};
    VkSemaphore semaphore{};
    VkFence fence{};
    bool active{false};
};
struct Generation {
    std::shared_ptr<Surface> surface;
    std::shared_ptr<NativeRasterPipeline> pipeline;
    std::shared_ptr<VulkanSampler> sampler;
    VkSwapchainKHR swapchain{};
    std::vector<std::shared_ptr<VulkanTexture>> images;
    std::vector<VkSemaphore> present_semaphores;
    std::uint32_t family{}, acquisition_limit{}, acquired_count{};
    VkExtent2D extent{};
    std::mutex mutex;
    std::vector<Acquired> available;
    std::atomic<bool> obsolete{false};
    ~Generation() {
        auto &n = *surface->native;
        std::scoped_lock lock{n.submit_mutex};
        if (swapchain)
            n.vk.vkQueueWaitIdle(n.queues[family]);
        for (auto &a : available) {
            if (!n.lost)
                n.vk.vkWaitForFences(n.device, 1, &a.fence, VK_TRUE, UINT64_MAX);
            n.vk.vkDestroyFence(n.device, a.fence, nullptr);
            n.vk.vkDestroySemaphore(n.device, a.semaphore, nullptr);
        }
        images.clear();
        for (auto s : present_semaphores)
            n.vk.vkDestroySemaphore(n.device, s, nullptr);
        if (swapchain)
            n.vk.vkDestroySwapchainKHR(n.device, swapchain, nullptr);
    }
};
struct Lease {
    std::shared_ptr<Generation> generation;
    Acquired acquired;
    bool submitted{false};
    ~Lease() {
        auto &g = *generation;
        auto &n = *g.surface->native;
        if (!submitted) {
            std::scoped_lock lock{g.mutex};
            g.available.push_back(acquired);
        } else {
            // The owning NativeSubmission retires only after the acquire wait
            // has been consumed by the GPU. The per-image present semaphore
            // belongs to the generation, not to this completion point.
            // Consuming the acquire semaphore does not retire the independent
            // acquisition fence signal operation on every WSI implementation.
            if (acquired.active && !n.lost)
                n.vk.vkWaitForFences(n.device, 1, &acquired.fence, VK_TRUE, UINT64_MAX);
            n.vk.vkDestroyFence(n.device, acquired.fence, nullptr);
            n.vk.vkDestroySemaphore(n.device, acquired.semaphore, nullptr);
        }
    }
};

std::shared_ptr<NativeRasterPipeline> display_pipeline(std::shared_ptr<NativeDevice> native,
                                                       VkFormat format) {
    using namespace graphics;
    using namespace dsl;
    using Output = StageIO<Position, Varying<"uv", float2, 0>>;
    using Input = StageIO<Varying<"uv", float2, 0>>;
    using ColorOutput = StageIO<Color<0, float4>>;
    using Resources =
        ResourceContract<Resource<"image", TextureRead<float4>>, Resource<"sampler", SamplerRef>>;
    auto vertex = make_vertex_shader<EmptyIO, Output>([](VertexInput<EmptyIO> in, VertexOutput<Output> out) {
        Var<float> x{-1.0f}, y{-1.0f};
        if_(in.vertex_id() == 1u, [&] { x.store(3.0f); });
        if_(in.vertex_id() == 2u, [&] { y.store(3.0f); });
        out.position(make_float4(x.load(), y.load(), 0.0f, 1.0f));
        out.set<0>(make_float2((x.load() + 1.0f) * 0.5f, 1.0f - (y.load() + 1.0f) * 0.5f));
    });
    auto fragment = make_fragment_shader<Input, ColorOutput, Resources>(
        [](FragmentInput<Input> in, FragmentOutput<ColorOutput> out, auto resources) {
            out.color(resources.template get<"image">().sample_level(resources.template get<"sampler">(),
                                                                     in.template get<0>(), 0.0f));
        });
    codegen::SpirvOptions options;
    options.varyings.push_back({0, 0, runes::type_of<float2>()});
    auto va = codegen::compile_spirv(vertex.ir_function(), options),
         fa = codegen::compile_spirv(fragment.ir_function(), options);
    if (!va)
        throw Failure{va.error()};
    if (!fa)
        throw Failure{fa.error()};
    return create_raster_pipeline(std::move(native), std::move(*va), std::move(*fa), {.color = format});
}

class PresentCommand final : public detail::ExtensionCommand {
    std::shared_ptr<detail::SwapchainImpl> _swapchain;
    std::shared_ptr<detail::TextureState> _source;
    std::shared_ptr<Lease> _lease;

  public:
    PresentCommand(std::shared_ptr<detail::SwapchainImpl> swapchain,
                   std::shared_ptr<detail::TextureState> source, std::shared_ptr<Lease> lease)
        : _swapchain{std::move(swapchain)}, _source{std::move(source)}, _lease{std::move(lease)} {}
    std::vector<detail::ResourceUsage> resource_usages() const override {
        return {{_source, runes::ResourceAccess::read, detail::PipelineStage::graphics},
                {_swapchain, runes::ResourceAccess::read_write, detail::PipelineStage::graphics}};
    }
    std::expected<void, Error> validate(DeviceId device) const override {
        if (device != _swapchain->device_id || device != _source->device_id)
            return std::unexpected(error("foreign presentation resource", ErrorCode::invalid_binding));
        return {};
    }
    std::expected<void, Error> encode(const detail::NativeCommandContext &context) const override {
        if (context.backend != detail::BackendKind::vulkan || !context.backend_context)
            return std::unexpected(
                error("Vulkan presentation requires a Vulkan stream", ErrorCode::unsupported));
        try {
            auto &e = *static_cast<VulkanCommandEncoder *>(context.backend_context);
            auto &n = e.native();
            auto g = _lease->generation;
            auto &image = *g->images[_lease->acquired.index];
            std::array<detail::ResourceBinding, 2> resources{};
            resources[0].kind = runes::ParameterKind::texture;
            resources[0].texture = _source;
            resources[1].kind = runes::ParameterKind::sampler;
            resources[1].sampler = g->sampler;
            VkDescriptorSet sets[]{e.bind(*g->pipeline->vertex, {}),
                                   e.bind(*g->pipeline->fragment, resources)};
            e.texture(image, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                      VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                      VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
            VkRenderingAttachmentInfo color{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
            color.imageView = image.view;
            color.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            color.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
            color.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            VkRenderingInfo render{VK_STRUCTURE_TYPE_RENDERING_INFO};
            render.renderArea.extent = g->extent;
            render.layerCount = 1;
            render.colorAttachmentCount = 1;
            render.pColorAttachments = &color;
            e.flush();
            n.vk.vkCmdBeginRendering(e.cb(), &render);
            VkViewport viewport{0,
                                static_cast<float>(g->extent.height),
                                static_cast<float>(g->extent.width),
                                -static_cast<float>(g->extent.height),
                                0,
                                1};
            VkRect2D scissor{{0, 0}, g->extent};
            n.vk.vkCmdSetViewport(e.cb(), 0, 1, &viewport);
            n.vk.vkCmdSetScissor(e.cb(), 0, 1, &scissor);
            n.vk.vkCmdBindPipeline(e.cb(), VK_PIPELINE_BIND_POINT_GRAPHICS, g->pipeline->pipeline);
            n.vk.vkCmdBindDescriptorSets(e.cb(), VK_PIPELINE_BIND_POINT_GRAPHICS, g->pipeline->layout, 0, 2,
                                         sets, 0, nullptr);
            n.vk.vkCmdDraw(e.cb(), 3, 1, 0, 0);
            n.vk.vkCmdEndRendering(e.cb());
            e.texture(image, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                      VK_ACCESS_2_NONE);
            VkSemaphoreSubmitInfo wait{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
            wait.semaphore = _lease->acquired.semaphore;
            wait.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
            e.work.waits.push_back(wait);
            VkSemaphoreSubmitInfo signal{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
            signal.semaphore = g->present_semaphores[_lease->acquired.index];
            signal.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
            e.work.signals.push_back(signal);
            e.work.after_submit.push_back([lease = _lease] {
                auto &g = *lease->generation;
                auto &n = *g.surface->native;
                std::scoped_lock lock{g.mutex};
                lease->submitted = true;
                VkPresentInfoKHR present{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
                present.swapchainCount = 1;
                present.pSwapchains = &g.swapchain;
                present.pImageIndices = &lease->acquired.index;
                present.waitSemaphoreCount = 1;
                present.pWaitSemaphores = &g.present_semaphores[lease->acquired.index];
                auto r = n.vk.vkQueuePresentKHR(n.queues[g.family], &present);
                --g.acquired_count;
                if (r == VK_SUBOPTIMAL_KHR || r == VK_ERROR_OUT_OF_DATE_KHR)
                    g.obsolete = true;
                else {
                    if (r != VK_SUCCESS)
                        g.obsolete = true;
                    if (r == VK_ERROR_DEVICE_LOST)
                        n.lost = true;
                    check(r, "present swapchain");
                }
            });
            return {};
        } catch (const Failure &f) {
            return std::unexpected(f.error);
        }
    }
};

class VulkanSwapchain final : public detail::SwapchainImpl,
                              public std::enable_shared_from_this<VulkanSwapchain> {
    std::shared_ptr<Surface> _surface;
    std::shared_ptr<Generation> _generation;
    std::shared_ptr<VulkanDevice> _device;
    std::mutex _mutex;

    std::shared_ptr<Generation> create(SwapchainOptions options) {
        auto n = _surface->native;
        VkSurfaceCapabilitiesKHR caps{};
        check(n->instance_api.vkGetPhysicalDeviceSurfaceCapabilitiesKHR(n->physical, _surface->handle, &caps),
              "query surface capabilities");
        VkExtent2D extent = caps.currentExtent;
        if (extent.width == UINT32_MAX)
            extent = {std::clamp(options.width, caps.minImageExtent.width, caps.maxImageExtent.width),
                      std::clamp(options.height, caps.minImageExtent.height, caps.maxImageExtent.height)};
        if (!extent.width || !extent.height)
            return {};
        auto g = std::make_shared<Generation>();
        g->surface = _surface;
        g->extent = extent;
        bool supported = false;
        for (unsigned k = 0; k < n->queues.size(); ++k) {
            const unsigned index = k == 0 ? n->family : k <= n->family ? k - 1 : k;
            VkBool32 present{};
            check(n->instance_api.vkGetPhysicalDeviceSurfaceSupportKHR(n->physical, index, _surface->handle,
                                                                       &present),
                  "query presentation queue");
            if (present && n->queues[index]) {
                g->family = index;
                supported = true;
                break;
            }
        }
        if (!supported)
            throw Failure{error("no queue supports this surface", ErrorCode::unsupported)};
        std::uint32_t count{};
        check(n->instance_api.vkGetPhysicalDeviceSurfaceFormatsKHR(n->physical, _surface->handle, &count,
                                                                   nullptr),
              "query surface formats");
        std::vector<VkSurfaceFormatKHR> formats(count);
        check(n->instance_api.vkGetPhysicalDeviceSurfaceFormatsKHR(n->physical, _surface->handle, &count,
                                                                   formats.data()),
              "query surface formats");
        auto format = std::find_if(formats.begin(), formats.end(), [](auto f) {
            return (f.format == VK_FORMAT_B8G8R8A8_UNORM || f.format == VK_FORMAT_R8G8B8A8_UNORM) &&
                   f.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
        });
        if (format == formats.end())
            throw Failure{error("surface has no RGBA8/BGRA8 UNORM format", ErrorCode::unsupported)};
        check(n->instance_api.vkGetPhysicalDeviceSurfacePresentModesKHR(n->physical, _surface->handle, &count,
                                                                        nullptr),
              "query present modes");
        std::vector<VkPresentModeKHR> modes(count);
        check(n->instance_api.vkGetPhysicalDeviceSurfacePresentModesKHR(n->physical, _surface->handle, &count,
                                                                        modes.data()),
              "query present modes");
        VkPresentModeKHR mode = VK_PRESENT_MODE_FIFO_KHR;
        if (!options.vsync)
            for (auto candidate : {VK_PRESENT_MODE_MAILBOX_KHR, VK_PRESENT_MODE_IMMEDIATE_KHR}) {
                if (std::find(modes.begin(), modes.end(), candidate) != modes.end()) {
                    mode = candidate;
                    break;
                }
            }
        auto image_count = std::max(options.buffer_count, caps.minImageCount);
        if (caps.maxImageCount)
            image_count = std::min(image_count, caps.maxImageCount);
        if (!(caps.supportedUsageFlags & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT))
            throw Failure{error("surface cannot be a color attachment", ErrorCode::unsupported)};
        VkSwapchainCreateInfoKHR create{VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR};
        create.surface = _surface->handle;
        create.minImageCount = image_count;
        create.imageFormat = format->format;
        create.imageColorSpace = format->colorSpace;
        create.imageExtent = extent;
        create.imageArrayLayers = 1;
        create.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
        create.preTransform = caps.currentTransform;
        create.presentMode = mode;
        create.clipped = VK_TRUE;
        for (auto alpha : {VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR, VK_COMPOSITE_ALPHA_PRE_MULTIPLIED_BIT_KHR,
                           VK_COMPOSITE_ALPHA_POST_MULTIPLIED_BIT_KHR, VK_COMPOSITE_ALPHA_INHERIT_BIT_KHR})
            if (caps.supportedCompositeAlpha & alpha) {
                create.compositeAlpha = alpha;
                break;
            }
        std::uint32_t families[]{n->family, g->family};
        if (families[0] != families[1]) {
            create.imageSharingMode = VK_SHARING_MODE_CONCURRENT;
            create.queueFamilyIndexCount = 2;
            create.pQueueFamilyIndices = families;
        }
        if (_generation) {
            create.oldSwapchain = _generation->swapchain;
            _generation->obsolete = true;
        }
        std::scoped_lock queue_lock{n->submit_mutex};
        check(n->vk.vkCreateSwapchainKHR(n->device, &create, nullptr, &g->swapchain), "create swapchain");
        check(n->vk.vkGetSwapchainImagesKHR(n->device, g->swapchain, &count, nullptr),
              "query swapchain images");
        std::vector<VkImage> images(count);
        check(n->vk.vkGetSwapchainImagesKHR(n->device, g->swapchain, &count, images.data()),
              "query swapchain images");
        g->acquisition_limit = count - caps.minImageCount + 1;
        g->available.reserve(count);
        g->images.reserve(count);
        g->present_semaphores.reserve(count);
        for (auto handle : images) {
            auto t = std::make_shared<VulkanTexture>();
            t->native = n;
            t->image = handle;
            t->vk_format = format->format;
            t->width = extent.width;
            t->height = extent.height;
            VkImageViewCreateInfo view{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
            view.image = handle;
            view.viewType = VK_IMAGE_VIEW_TYPE_2D;
            view.format = format->format;
            view.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            check(n->vk.vkCreateImageView(n->device, &view, nullptr, &t->view), "create swapchain view");
            g->images.push_back(std::move(t));
            VkSemaphoreCreateInfo semaphore{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
            VkSemaphore signal{};
            check(n->vk.vkCreateSemaphore(n->device, &semaphore, nullptr, &signal),
                  "create presentation semaphore");
            g->present_semaphores.push_back(signal);
        }
        g->pipeline = display_pipeline(n, format->format);
        g->sampler = std::dynamic_pointer_cast<VulkanSampler>(
            _device->create_sampler(n->linear_filter ? detail::Filter::linear : detail::Filter::nearest,
                                    detail::AddressMode::clamp_to_edge, detail::AddressMode::clamp_to_edge));
        return g;
    }

  public:
    VulkanSwapchain(std::shared_ptr<VulkanDevice> device, std::shared_ptr<Surface> surface)
        : _surface{std::move(surface)}, _device{std::move(device)} {}
    std::expected<void, Error> configure(SwapchainOptions value) override {
        try {
            std::scoped_lock lock{_mutex};
            if (!value.width || !value.height || value.buffer_count < 2)
                return std::unexpected(error("invalid swapchain options", ErrorCode::invalid_binding));
            auto replacement = create(value);
            _generation = std::move(replacement);
            options = value;
            return {};
        } catch (const Failure &f) {
            return std::unexpected(f.error);
        }
    }
    std::expected<std::shared_ptr<detail::ExtensionCommand>, Error>
    prepare_present(std::shared_ptr<detail::TextureState> image) override {
        try {
            std::scoped_lock lock{_mutex};
            if (!_generation || _generation->obsolete)
                _generation = create(options);
            if (!_generation)
                return std::shared_ptr<detail::ExtensionCommand>{};
            auto g = _generation;
            auto &n = *g->surface->native;
            auto lease = std::make_shared<Lease>();
            lease->generation = g;
            std::unique_lock acquisition_lock{g->mutex};
            if (!g->available.empty()) {
                lease->acquired = g->available.back();
                g->available.pop_back();
            } else {
                // No acquisition was made: suppress Lease's recycle path.
                lease->submitted = true;
                if (g->acquired_count >= g->acquisition_limit)
                    return std::shared_ptr<detail::ExtensionCommand>{};
                VkSemaphoreCreateInfo semaphore{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
                VkFenceCreateInfo fence{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
                check(n.vk.vkCreateSemaphore(n.device, &semaphore, nullptr, &lease->acquired.semaphore),
                      "create acquire semaphore");
                check(n.vk.vkCreateFence(n.device, &fence, nullptr, &lease->acquired.fence),
                      "create acquire fence");
                auto status = n.vk.vkAcquireNextImageKHR(n.device, g->swapchain, 0, lease->acquired.semaphore,
                                                         lease->acquired.fence, &lease->acquired.index);
                if (status == VK_NOT_READY || status == VK_TIMEOUT)
                    return std::shared_ptr<detail::ExtensionCommand>{};
                if (status == VK_ERROR_OUT_OF_DATE_KHR) {
                    g->obsolete = true;
                    return std::shared_ptr<detail::ExtensionCommand>{};
                }
                if (status == VK_SUBOPTIMAL_KHR)
                    g->obsolete = true;
                else
                    check(status, "acquire swapchain image");
                lease->acquired.active = true;
                lease->submitted = false;
                ++g->acquired_count;
            }
            acquisition_lock.unlock();
            return std::make_shared<PresentCommand>(shared_from_this(), std::move(image), std::move(lease));
        } catch (const Failure &f) {
            return std::unexpected(f.error);
        }
    }
};
} // namespace

std::expected<std::shared_ptr<detail::SwapchainImpl>, Error>
VulkanDevice::create_swapchain(NativeSurface surface, SwapchainOptions options) {
    if (!native->swapchain_supported)
        return std::unexpected(error("VK_KHR_swapchain is unavailable", ErrorCode::unsupported));
    try {
        auto s = std::make_shared<Surface>();
        s->native = native;
#ifdef VK_USE_PLATFORM_WIN32_KHR
        if (surface.kind == SurfaceKind::win32_window && native->instance_api.vkCreateWin32SurfaceKHR) {
            VkWin32SurfaceCreateInfoKHR create{VK_STRUCTURE_TYPE_WIN32_SURFACE_CREATE_INFO_KHR};
            create.hwnd = static_cast<HWND>(surface.handle);
            create.hinstance = reinterpret_cast<HINSTANCE>(GetWindowLongPtrW(create.hwnd, GWLP_HINSTANCE));
            check(
                native->instance_api.vkCreateWin32SurfaceKHR(native->instance, &create, nullptr, &s->handle),
                "create Win32 surface");
        }
#endif
#ifdef VK_USE_PLATFORM_XLIB_KHR
        if (surface.kind == SurfaceKind::xlib_window && native->instance_api.vkCreateXlibSurfaceKHR) {
            VkXlibSurfaceCreateInfoKHR create{VK_STRUCTURE_TYPE_XLIB_SURFACE_CREATE_INFO_KHR};
            create.dpy = static_cast<Display *>(surface.display);
            create.window = static_cast<Window>(surface.window_id);
            check(native->instance_api.vkCreateXlibSurfaceKHR(native->instance, &create, nullptr, &s->handle),
                  "create Xlib surface");
        }
#endif
#ifdef VK_USE_PLATFORM_WAYLAND_KHR
        if (surface.kind == SurfaceKind::wayland_surface && native->instance_api.vkCreateWaylandSurfaceKHR) {
            VkWaylandSurfaceCreateInfoKHR create{VK_STRUCTURE_TYPE_WAYLAND_SURFACE_CREATE_INFO_KHR};
            create.display = static_cast<wl_display *>(surface.display);
            create.surface = static_cast<wl_surface *>(surface.handle);
            check(native->instance_api.vkCreateWaylandSurfaceKHR(native->instance, &create, nullptr,
                                                                 &s->handle),
                  "create Wayland surface");
        }
#endif
        if (!s->handle)
            return std::unexpected(error("unsupported native Vulkan surface", ErrorCode::unsupported));
        auto owner = std::static_pointer_cast<VulkanDevice>(shared_from_this());
        auto swapchain = std::make_shared<VulkanSwapchain>(owner, s);
        swapchain->owner = owner;
        swapchain->device_id = device_id();
        if (auto r = swapchain->configure(options); !r)
            return std::unexpected(r.error());
        return swapchain;
    } catch (const Failure &f) {
        return std::unexpected(f.error);
    }
}
} // namespace runes::vulkan
