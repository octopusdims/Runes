#include "vulkan_common.hpp"
#include <algorithm>
#include <cstring>
#include <iostream>
#include <numeric>

#ifdef RUNES_BACKEND_GRAPHICS
#include <runes/graphics/detail/device_interface.hpp>
namespace runes::graphics {
std::expected<std::shared_ptr<runes::detail::DeviceExtension>, Error>
create_vulkan_raster_extension(const std::shared_ptr<runes::detail::DeviceImpl> &);
}
#endif

namespace runes::vulkan {
#ifdef RUNES_BACKEND_RAYTRACING
std::expected<std::shared_ptr<runes::detail::DeviceExtension>, Error>
create_raytracing_extension(const std::shared_ptr<runes::detail::DeviceImpl> &);
#endif
namespace {
VKAPI_ATTR VkBool32 VKAPI_CALL validation(VkDebugUtilsMessageSeverityFlagBitsEXT severity,
                                          VkDebugUtilsMessageTypeFlagsEXT,
                                          const VkDebugUtilsMessengerCallbackDataEXT *data, void *user) {
    if (severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT)
        static_cast<NativeDevice *>(user)->validation_errors.fetch_add(1);
    std::cerr << ((severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT) ? "Vulkan validation error: "
                                                                             : "Vulkan validation warning: ")
              << data->pMessage << '\n';
    return VK_FALSE;
}
template <class T> bool has(const std::vector<T> &extensions, const char *name) {
    return std::any_of(extensions.begin(), extensions.end(),
                       [&](auto &e) { return std::strcmp(e.extensionName, name) == 0; });
}
} // namespace

NativeDevice::~NativeDevice() {
    if (device) {
        vk.vkDeviceWaitIdle(device);
        if (allocator)
            vmaDestroyAllocator(allocator);
        vk.vkDestroyDevice(device, nullptr);
    }
    if (messenger)
        instance_api.vkDestroyDebugUtilsMessengerEXT(instance, messenger, nullptr);
    if (instance)
        instance_api.vkDestroyInstance(instance, nullptr);
}

std::expected<Device, Error> create_device(DeviceOptions options) {
    try {
        static std::mutex loader_mutex;
        auto n = std::make_shared<NativeDevice>();
        {
            std::scoped_lock loader_lock{loader_mutex};
            static const VkResult initialized = volkInitialize();
            if (initialized != VK_SUCCESS)
                return std::unexpected(error("Vulkan loader is unavailable", ErrorCode::backend_unavailable));
            if (volkGetInstanceVersion() < VK_API_VERSION_1_3)
                return std::unexpected(
                    error("Vulkan 1.3 loader is required", ErrorCode::backend_unavailable));
            std::uint32_t count{};
            check(vkEnumerateInstanceExtensionProperties(nullptr, &count, nullptr),
                  "enumerate instance extensions");
            std::vector<VkExtensionProperties> available(count);
            check(vkEnumerateInstanceExtensionProperties(nullptr, &count, available.data()),
                  "enumerate instance extensions");
            std::vector<const char *> extensions;
            for (const char *e :
                 {"VK_KHR_surface", "VK_KHR_win32_surface", "VK_KHR_xlib_surface", "VK_KHR_wayland_surface"})
                if (has(available, e))
                    extensions.push_back(e);
            const char *layer = "VK_LAYER_KHRONOS_validation";
            if (options.validation) {
                check(vkEnumerateInstanceLayerProperties(&count, nullptr), "enumerate validation layers");
                std::vector<VkLayerProperties> layers(count);
                check(vkEnumerateInstanceLayerProperties(&count, layers.data()),
                      "enumerate validation layers");
                if (!std::any_of(layers.begin(), layers.end(),
                                 [&](auto &l) { return std::strcmp(l.layerName, layer) == 0; }))
                    return std::unexpected(
                        error("VK_LAYER_KHRONOS_validation was requested but is not installed",
                              ErrorCode::unsupported));
                if (!has(available, VK_EXT_DEBUG_UTILS_EXTENSION_NAME))
                    return std::unexpected(
                        error("Vulkan debug utils are unavailable", ErrorCode::unsupported));
                extensions.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
            }
            VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
            app.pApplicationName = "Runes";
            app.apiVersion = VK_API_VERSION_1_3;
            VkInstanceCreateInfo create{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
            create.pApplicationInfo = &app;
            create.enabledExtensionCount = static_cast<std::uint32_t>(extensions.size());
            create.ppEnabledExtensionNames = extensions.data();
            if (options.validation) {
                create.enabledLayerCount = 1;
                create.ppEnabledLayerNames = &layer;
            }
            const auto created = vkCreateInstance(&create, nullptr, &n->instance);
            if (created == VK_ERROR_INCOMPATIBLE_DRIVER)
                return std::unexpected(
                    error("no compatible Vulkan driver is installed", ErrorCode::backend_unavailable));
            check(created, "create instance");
            volkLoadInstanceTable(&n->instance_api, n->instance);
            // Installed volk libraries may have been built without WSI platform
            // defines. Load the selected platform entry points explicitly.
#ifdef VK_USE_PLATFORM_WIN32_KHR
            n->instance_api.vkCreateWin32SurfaceKHR = reinterpret_cast<PFN_vkCreateWin32SurfaceKHR>(
                vkGetInstanceProcAddr(n->instance, "vkCreateWin32SurfaceKHR"));
#endif
#ifdef VK_USE_PLATFORM_XLIB_KHR
            n->instance_api.vkCreateXlibSurfaceKHR = reinterpret_cast<PFN_vkCreateXlibSurfaceKHR>(
                vkGetInstanceProcAddr(n->instance, "vkCreateXlibSurfaceKHR"));
#endif
#ifdef VK_USE_PLATFORM_WAYLAND_KHR
            n->instance_api.vkCreateWaylandSurfaceKHR = reinterpret_cast<PFN_vkCreateWaylandSurfaceKHR>(
                vkGetInstanceProcAddr(n->instance, "vkCreateWaylandSurfaceKHR"));
#endif
        }
        if (options.validation) {
            VkDebugUtilsMessengerCreateInfoEXT debug{VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT};
            debug.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT |
                                    VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT;
            debug.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
                                VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT |
                                VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT;
            debug.pfnUserCallback = validation;
            debug.pUserData = n.get();
            check(n->instance_api.vkCreateDebugUtilsMessengerEXT(n->instance, &debug, nullptr, &n->messenger),
                  "create validation messenger");
        }
        std::uint32_t count{};
        check(n->instance_api.vkEnumeratePhysicalDevices(n->instance, &count, nullptr), "enumerate GPUs");
        std::vector<VkPhysicalDevice> devices(count);
        check(n->instance_api.vkEnumeratePhysicalDevices(n->instance, &count, devices.data()),
              "enumerate GPUs");
        std::vector<unsigned> order(count);
        std::iota(order.begin(), order.end(), 0u);
        const auto score = [&](unsigned i) {
            VkPhysicalDeviceProperties p{};
            n->instance_api.vkGetPhysicalDeviceProperties(devices[i], &p);
            return p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU     ? 0
                   : p.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ? 1
                                                                            : 2;
        };
        std::stable_sort(order.begin(), order.end(), [&](auto a, auto b) { return score(a) < score(b); });
        if (options.device_index) {
            if (*options.device_index >= count)
                return std::unexpected(
                    error("Vulkan device index is out of range", ErrorCode::invalid_binding));
            order = {*options.device_index};
        }
        for (auto index : order) {
            VkPhysicalDeviceProperties properties{};
            n->instance_api.vkGetPhysicalDeviceProperties(devices[index], &properties);
            if (properties.apiVersion < VK_API_VERSION_1_3)
                continue;
            VkPhysicalDeviceVulkan13Features f13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
            VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
            f12.pNext = &f13;
            VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
            f2.pNext = &f12;
            n->instance_api.vkGetPhysicalDeviceFeatures2(devices[index], &f2);
            if (!f12.timelineSemaphore || !f13.synchronization2 || !f13.dynamicRendering || !f13.maintenance4)
                continue;
            n->instance_api.vkGetPhysicalDeviceQueueFamilyProperties(devices[index], &count, nullptr);
            std::vector<VkQueueFamilyProperties> families(count);
            n->instance_api.vkGetPhysicalDeviceQueueFamilyProperties(devices[index], &count, families.data());
            auto family = std::find_if(families.begin(), families.end(), [](auto &q) {
                return q.queueCount && (q.queueFlags & (VK_QUEUE_COMPUTE_BIT | VK_QUEUE_GRAPHICS_BIT)) ==
                                           (VK_QUEUE_COMPUTE_BIT | VK_QUEUE_GRAPHICS_BIT);
            });
            if (family == families.end())
                continue;
            n->physical = devices[index];
            n->properties = properties;
            n->family = static_cast<std::uint32_t>(family - families.begin());
            n->families = std::move(families);
            break;
        }
        if (!n->physical)
            return std::unexpected(error("no suitable Vulkan 1.3 device (timelineSemaphore, "
                                         "synchronization2, dynamicRendering, maintenance4)",
                                         ErrorCode::backend_unavailable));
        check(n->instance_api.vkEnumerateDeviceExtensionProperties(n->physical, nullptr, &count, nullptr),
              "enumerate device extensions");
        std::vector<VkExtensionProperties> available(count);
        check(n->instance_api.vkEnumerateDeviceExtensionProperties(n->physical, nullptr, &count,
                                                                   available.data()),
              "enumerate device extensions");
        n->swapchain_supported = has(available, VK_KHR_SWAPCHAIN_EXTENSION_NAME);
        std::vector<const char *> device_extensions;
        if (n->swapchain_supported) device_extensions.push_back(VK_KHR_SWAPCHAIN_EXTENSION_NAME);
        VkPhysicalDeviceAccelerationStructureFeaturesKHR acceleration_features{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR};
        VkPhysicalDeviceRayQueryFeaturesKHR ray_features{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR};
#ifdef RUNES_BACKEND_RAYTRACING
        if (has(available, VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME) &&
            has(available, VK_KHR_RAY_QUERY_EXTENSION_NAME) &&
            has(available, VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME)) {
            VkPhysicalDeviceVulkan12Features supported12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
            supported12.pNext = &acceleration_features;
            acceleration_features.pNext = &ray_features;
            VkPhysicalDeviceFeatures2 features{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
            features.pNext = &supported12;
            n->instance_api.vkGetPhysicalDeviceFeatures2(n->physical, &features);
            n->ray_tracing = supported12.bufferDeviceAddress && acceleration_features.accelerationStructure && ray_features.rayQuery;
            if (n->ray_tracing) {
                device_extensions.insert(device_extensions.end(), {VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME,
                    VK_KHR_RAY_QUERY_EXTENSION_NAME, VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME});
                VkPhysicalDeviceProperties2 properties{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
                properties.pNext = &n->acceleration_limits;
                n->instance_api.vkGetPhysicalDeviceProperties2(n->physical, &properties);
            }
        }
#endif
        acceleration_features = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR};
        ray_features = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR};
        VkPhysicalDeviceVulkan13Features f13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
        f13.synchronization2 = f13.dynamicRendering = f13.maintenance4 = VK_TRUE;
        VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
        f12.pNext = &f13;
        f12.timelineSemaphore = VK_TRUE;
        if (n->ray_tracing) {
            f12.bufferDeviceAddress = VK_TRUE;
            f13.pNext = &acceleration_features;
            acceleration_features.accelerationStructure = VK_TRUE;
            acceleration_features.pNext = &ray_features;
            ray_features.rayQuery = VK_TRUE;
        }
        float priority = 1;
        std::vector<VkDeviceQueueCreateInfo> queues;
        for (unsigned k = 0; k < n->families.size(); ++k)
            if (n->families[k].queueCount) {
                VkDeviceQueueCreateInfo q{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
                q.queueFamilyIndex = k;
                q.queueCount = 1;
                q.pQueuePriorities = &priority;
                queues.push_back(q);
            }
        VkDeviceCreateInfo create{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
        create.pNext = &f12;
        VkPhysicalDeviceFeatures supported{};
        n->instance_api.vkGetPhysicalDeviceFeatures(n->physical, &supported);
        VkPhysicalDeviceFeatures enabled{};
        enabled.vertexPipelineStoresAndAtomics = supported.vertexPipelineStoresAndAtomics;
        enabled.fragmentStoresAndAtomics = supported.fragmentStoresAndAtomics;
        n->vertex_stores = enabled.vertexPipelineStoresAndAtomics;
        n->fragment_stores = enabled.fragmentStoresAndAtomics;
        create.pEnabledFeatures = &enabled;
        create.queueCreateInfoCount = static_cast<unsigned>(queues.size());
        create.pQueueCreateInfos = queues.data();
        create.enabledExtensionCount = static_cast<unsigned>(device_extensions.size());
        create.ppEnabledExtensionNames = device_extensions.data();
        check(n->instance_api.vkCreateDevice(n->physical, &create, nullptr, &n->device),
              "create logical device");
        volkLoadDeviceTable(&n->vk, n->device);
        n->queues.resize(n->families.size());
        for (auto &q : queues)
            n->vk.vkGetDeviceQueue(n->device, q.queueFamilyIndex, 0, &n->queues[q.queueFamilyIndex]);
        VmaVulkanFunctions functions{};
        functions.vkGetInstanceProcAddr = vkGetInstanceProcAddr;
        functions.vkGetDeviceProcAddr = n->instance_api.vkGetDeviceProcAddr;
        VmaAllocatorCreateInfo alloc{};
        if (n->ray_tracing) alloc.flags = VMA_ALLOCATOR_CREATE_BUFFER_DEVICE_ADDRESS_BIT;
        alloc.physicalDevice = n->physical;
        alloc.device = n->device;
        alloc.instance = n->instance;
        alloc.vulkanApiVersion = VK_API_VERSION_1_3;
        alloc.pVulkanFunctions = &functions;
        check(vmaCreateAllocator(&alloc, &n->allocator), "create memory allocator");
        auto &l = n->properties.limits;
        n->capabilities = {.max_threadgroup_size_x = l.maxComputeWorkGroupSize[0],
                           .max_threadgroup_size_y = l.maxComputeWorkGroupSize[1],
                           .max_threadgroup_size_z = l.maxComputeWorkGroupSize[2],
                           .max_threads_per_threadgroup = l.maxComputeWorkGroupInvocations,
                           .max_shared_memory_bytes = l.maxComputeSharedMemorySize,
                           .non_uniform_threadgroups = true,
                           .native_graphics = true,
                           .presentation = n->swapchain_supported,
                           .gpu_timing = n->families[n->family].timestampValidBits != 0,
                           .ray_tracing = n->ray_tracing};
        VkFormatProperties formats{};
        n->instance_api.vkGetPhysicalDeviceFormatProperties(n->physical, VK_FORMAT_R32G32B32A32_SFLOAT,
                                                            &formats);
        n->linear_filter =
            (formats.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT) != 0;
        return Device{std::make_shared<VulkanDevice>(std::move(n))};
    } catch (const Failure &f) {
        return std::unexpected(f.error);
    } catch (const std::exception &e) {
        return std::unexpected(error(e.what(), ErrorCode::backend_unavailable));
    }
}
std::expected<std::shared_ptr<detail::StreamImpl>, Error> VulkanDevice::create_stream() {
    try {
        return std::make_shared<VulkanStream>(native, device_id());
    } catch (const Failure &f) {
        return std::unexpected(f.error);
    }
}
std::expected<std::shared_ptr<detail::DeviceExtension>, Error>
VulkanDevice::extension(std::string_view name) {
#ifdef RUNES_BACKEND_RAYTRACING
    if (name == "runes.raytracing") return create_raytracing_extension(shared_from_this());
#endif
#ifdef RUNES_BACKEND_GRAPHICS
    if (name == graphics::detail::GraphicsDeviceImpl::extension_name) {
        return graphics::create_vulkan_raster_extension(shared_from_this());
    }
#endif
    return detail::DeviceImpl::extension(name);
}

} // namespace runes::vulkan
