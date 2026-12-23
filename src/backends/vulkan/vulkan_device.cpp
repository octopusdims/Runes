#include <runes/runtime/rhi/compute_features.hpp>
#include "vulkan_device.hpp"
#include "vulkan_stream.hpp"
#include "vulkan_loader.hpp"
#include <runes/runtime/rhi/cooperative_matmul.hpp>
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <numeric>

#ifdef RUNES_BACKEND_GRAPHICS
#include <runes/graphics/device_interface.hpp>
namespace runes::vulkan::detail {
std::expected<std::shared_ptr<runes::rhi::DeviceExtension>, Error>
create_vulkan_raster_extension(const std::shared_ptr<runes::rhi::DeviceImpl> &);
}
#endif

namespace runes::vulkan::detail {
std::expected<std::shared_ptr<rhi::DeviceExtension>, Error>
create_cooperative_matmul_extension(const std::shared_ptr<VulkanDevice> &owner);
#ifdef RUNES_BACKEND_RAYTRACING
std::expected<std::shared_ptr<runes::rhi::DeviceExtension>, Error>
create_raytracing_extension(const std::shared_ptr<runes::rhi::DeviceImpl> &);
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

ComputeFeature feature(bool supported, bool enabled) {
    return {.known = true, .supported = supported, .enabled = supported && enabled};
}

#ifdef VK_KHR_cooperative_matrix
MatrixComponent matrix_component(VkComponentTypeKHR type) {
    switch (type) {
    case VK_COMPONENT_TYPE_FLOAT16_KHR:
        return MatrixComponent::float16;
    case VK_COMPONENT_TYPE_FLOAT32_KHR:
        return MatrixComponent::float32;
    case VK_COMPONENT_TYPE_FLOAT64_KHR:
        return MatrixComponent::float64;
    case VK_COMPONENT_TYPE_SINT8_KHR:
        return MatrixComponent::sint8;
    case VK_COMPONENT_TYPE_UINT8_KHR:
        return MatrixComponent::uint8;
    case VK_COMPONENT_TYPE_SINT16_KHR:
        return MatrixComponent::sint16;
    case VK_COMPONENT_TYPE_UINT16_KHR:
        return MatrixComponent::uint16;
    case VK_COMPONENT_TYPE_SINT32_KHR:
        return MatrixComponent::sint32;
    case VK_COMPONENT_TYPE_UINT32_KHR:
        return MatrixComponent::uint32;
    case VK_COMPONENT_TYPE_SINT64_KHR:
        return MatrixComponent::sint64;
    case VK_COMPONENT_TYPE_UINT64_KHR:
        return MatrixComponent::uint64;
#ifdef VK_KHR_shader_bfloat16
    case VK_COMPONENT_TYPE_BFLOAT16_KHR:
        return MatrixComponent::bfloat16;
#endif
    default:
        return MatrixComponent::unknown;
    }
}
#endif

// Keep query and enable structures distinct: advertising a feature never
// silently adds it to vkCreateDevice. All structures outlive that call.
struct OptionalComputeFeatures {
    VkPhysicalDeviceFeatures2 supported{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    VkPhysicalDeviceVulkan11Features f11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
    VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    VkPhysicalDeviceVulkan13Features f13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
#ifdef VK_EXT_shader_atomic_float
    VkPhysicalDeviceShaderAtomicFloatFeaturesEXT atomics{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT};
    VkPhysicalDeviceShaderAtomicFloatFeaturesEXT enabled_atomics{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT};
#endif
#ifdef VK_KHR_cooperative_matrix
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR matrix{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR enabled_matrix{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
#endif
#ifdef VK_KHR_shader_bfloat16
    VkPhysicalDeviceShaderBfloat16FeaturesKHR bfloat{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_BFLOAT16_FEATURES_KHR};
#endif

    OptionalComputeFeatures(NativeDevice &n, const std::vector<VkExtensionProperties> &extensions, bool enable) {
        supported.pNext = &f11;
        f11.pNext = &f12;
        f12.pNext = &f13;
#ifdef VK_EXT_shader_atomic_float
        const bool has_atomics = has(extensions, VK_EXT_SHADER_ATOMIC_FLOAT_EXTENSION_NAME);
        if (has_atomics) {
            atomics.pNext = f13.pNext;
            f13.pNext = &atomics;
        }
#endif
#ifdef VK_KHR_cooperative_matrix
        const bool has_matrix = has(extensions, VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
        if (has_matrix) {
            matrix.pNext = f13.pNext;
            f13.pNext = &matrix;
        }
#endif
#ifdef VK_KHR_shader_bfloat16
        const bool has_bfloat = has(extensions, VK_KHR_SHADER_BFLOAT16_EXTENSION_NAME);
        if (has_bfloat) {
            bfloat.pNext = f13.pNext;
            f13.pNext = &bfloat;
        }
#endif
        n.instance_api.vkGetPhysicalDeviceFeatures2(n.physical, &supported);
        VkPhysicalDeviceSubgroupProperties subgroup{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES};
        VkPhysicalDeviceVulkan13Properties p13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES};
        VkPhysicalDeviceProperties2 properties{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
        properties.pNext = &subgroup;
        subgroup.pNext = &p13;
        n.instance_api.vkGetPhysicalDeviceProperties2(n.physical, &properties);
        auto &result = n.compute_features;
        auto &s = result.subgroup;
        s.default_size = subgroup.subgroupSize;
        s.min_size = p13.minSubgroupSize;
        s.max_size = p13.maxSubgroupSize;
        const bool compute = subgroup.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT;
        const auto op = [&](VkSubgroupFeatureFlagBits flag) {
            const bool available = compute && (subgroup.supportedOperations & flag);
            return feature(available, available); // Core operations have no feature-enable bit.
        };
        s.basic = op(VK_SUBGROUP_FEATURE_BASIC_BIT);
        s.vote = op(VK_SUBGROUP_FEATURE_VOTE_BIT);
        s.ballot = op(VK_SUBGROUP_FEATURE_BALLOT_BIT);
        s.shuffle = op(VK_SUBGROUP_FEATURE_SHUFFLE_BIT);
        s.shuffle_relative = op(VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT);
        s.arithmetic = op(VK_SUBGROUP_FEATURE_ARITHMETIC_BIT);
        s.clustered = op(VK_SUBGROUP_FEATURE_CLUSTERED_BIT);
        s.quad = op(VK_SUBGROUP_FEATURE_QUAD_BIT);
        s.size_query = s.lane_id_query = s.basic;
        s.sum_f32 = s.arithmetic;
        s.size_query.lowered = s.size_query.enabled;
        s.lane_id_query.lowered = s.lane_id_query.enabled;
        s.sum_f32.lowered = s.sum_f32.enabled;
        s.size_control =
            feature(f13.subgroupSizeControl && (p13.requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT), enable);
        s.full_subgroups = feature(f13.computeFullSubgroups, enable);
        s.extended_types = feature(f12.shaderSubgroupExtendedTypes, enable);
#ifdef VK_EXT_shader_atomic_float
        result.atomics.buffer_f32_add = feature(has_atomics && atomics.shaderBufferFloat32AtomicAdd, enable);
        result.atomics.buffer_f32_add.lowered = result.atomics.buffer_f32_add.enabled;
#endif
        auto &p = result.precision;
        p.storage_buffer_16bit = feature(f11.storageBuffer16BitAccess, enable);
        p.uniform_buffer_16bit = feature(f11.uniformAndStorageBuffer16BitAccess, enable);
        p.storage_buffer_8bit = feature(f12.storageBuffer8BitAccess, enable);
        p.uniform_buffer_8bit = feature(f12.uniformAndStorageBuffer8BitAccess, enable);
        p.float16_arithmetic = feature(f12.shaderFloat16, enable);
        p.int8_arithmetic = feature(f12.shaderInt8, enable);
        p.int16_arithmetic = feature(supported.features.shaderInt16, enable);
#ifdef VK_KHR_shader_bfloat16
        // Discovery only: BF16 has separate instruction and storage contracts,
        // and is not among the optional features enabled by this implementation.
        p.bfloat16_type = feature(has_bfloat && bfloat.shaderBFloat16Type, false);
        p.bfloat16_dot_product = feature(has_bfloat && bfloat.shaderBFloat16DotProduct, false);
        p.bfloat16_matrix = feature(has_bfloat && bfloat.shaderBFloat16CooperativeMatrix, false);
#endif
        auto &m = result.cooperative_matrix;
        // Existing buffer atomics use Device scope, including on opt-in devices.
        // Enabling the Vulkan memory model without its DeviceScope feature
        // would invalidate those shaders even when they use GLSL450 semantics.
        m.vulkan_memory_model = feature(f12.vulkanMemoryModel, enable && f12.vulkanMemoryModelDeviceScope);
        m.native_api = "VK_KHR_cooperative_matrix";
#ifdef VK_KHR_cooperative_matrix
        m.multiply_add = feature(has_matrix && matrix.cooperativeMatrix, m.vulkan_memory_model.enabled);
        if (has_matrix) {
            VkPhysicalDeviceCooperativeMatrixPropertiesKHR limits{
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_PROPERTIES_KHR};
            properties.pNext = &limits;
            n.instance_api.vkGetPhysicalDeviceProperties2(n.physical, &properties);
            m.compute_stage = limits.cooperativeMatrixSupportedStages & VK_SHADER_STAGE_COMPUTE_BIT;
            const auto enumerate = reinterpret_cast<PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR>(
                vkGetInstanceProcAddr(n.instance, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR"));
            if (!enumerate) throw Failure{error("cooperative matrix query entry point is unavailable")};
            for (unsigned attempt = 0; attempt < 4; ++attempt) {
                std::uint32_t count{};
                check(enumerate(n.physical, &count, nullptr), "count cooperative matrix modes");
                std::vector<VkCooperativeMatrixPropertiesKHR> modes(count);
                for (auto &mode : modes) mode.sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
                const auto status = enumerate(n.physical, &count, modes.data());
                if (status == VK_INCOMPLETE) continue;
                check(status, "enumerate cooperative matrix modes");
                modes.resize(count);
                for (const auto &mode : modes) {
                    m.modes.push_back({.m = mode.MSize,
                                       .n = mode.NSize,
                                       .k = mode.KSize,
                                       .a = matrix_component(mode.AType),
                                       .b = matrix_component(mode.BType),
                                       .accumulator = matrix_component(mode.CType),
                                       .result = matrix_component(mode.ResultType),
                                       .scope = mode.scope == VK_SCOPE_SUBGROUP_KHR    ? MatrixScope::subgroup
                                                : mode.scope == VK_SCOPE_WORKGROUP_KHR ? MatrixScope::workgroup
                                                                                       : MatrixScope::unknown,
                                       .saturating_accumulation = mode.saturatingAccumulation != 0,
                                       .native_a = std::uint32_t(mode.AType),
                                       .native_b = std::uint32_t(mode.BType),
                                       .native_accumulator = std::uint32_t(mode.CType),
                                       .native_result = std::uint32_t(mode.ResultType),
                                       .native_scope = std::uint32_t(mode.scope)});
                }
                m.modes_enumerated = true;
                break;
            }
            if (!m.modes_enumerated) throw Failure{error("cooperative matrix enumeration remained incomplete")};
        }
#else
        m.native_api = "VK_KHR_cooperative_matrix unavailable in build headers";
#endif
        result.query_notes =
            "Vulkan compute-stage properties and feature bits; matrix modes are driver-enumerated. "
            "Optional device features require explicit opt-in; BF16 remains discovery-only and disabled. "
            "Vulkan memory model and matrix enablement also require DeviceScope support for buffer atomics. "
            "Named subgroup operations and buffer FP32 atomic-add have scalar-DSL lowerings; "
            "mode scalar types and scope need independent validation before shader use.";
    }

    void enable(VkPhysicalDeviceVulkan11Features &out11, VkPhysicalDeviceVulkan12Features &out12,
                VkPhysicalDeviceVulkan13Features &out13, VkPhysicalDeviceFeatures &core,
                std::vector<const char *> &extensions, ComputeFeatures &result) {
        out11.storageBuffer16BitAccess = f11.storageBuffer16BitAccess;
        out11.uniformAndStorageBuffer16BitAccess = f11.uniformAndStorageBuffer16BitAccess;
        out12.storageBuffer8BitAccess = f12.storageBuffer8BitAccess;
        out12.uniformAndStorageBuffer8BitAccess = f12.uniformAndStorageBuffer8BitAccess;
        out12.shaderFloat16 = f12.shaderFloat16;
        out12.shaderInt8 = f12.shaderInt8;
        out12.shaderSubgroupExtendedTypes = f12.shaderSubgroupExtendedTypes;
        out12.vulkanMemoryModel = result.cooperative_matrix.vulkan_memory_model.enabled;
        out12.vulkanMemoryModelDeviceScope = out12.vulkanMemoryModel;
        out13.subgroupSizeControl = f13.subgroupSizeControl;
        out13.computeFullSubgroups = f13.computeFullSubgroups;
        core.shaderInt16 = supported.features.shaderInt16;
#ifdef VK_EXT_shader_atomic_float
        if (result.atomics.buffer_f32_add.enabled) {
            extensions.push_back(VK_EXT_SHADER_ATOMIC_FLOAT_EXTENSION_NAME);
            enabled_atomics.shaderBufferFloat32AtomicAdd = VK_TRUE;
            enabled_atomics.pNext = out13.pNext;
            out13.pNext = &enabled_atomics;
        }
#endif
#ifdef VK_KHR_cooperative_matrix
        if (result.cooperative_matrix.multiply_add.enabled) {
            extensions.push_back(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
            enabled_matrix.cooperativeMatrix = VK_TRUE;
            enabled_matrix.pNext = out13.pNext;
            out13.pNext = &enabled_matrix;
        }
#endif
    }
};
} // namespace

NativeDevice::~NativeDevice() {
    if (device) {
        vk.vkDeviceWaitIdle(device);
        if (allocator) vmaDestroyAllocator(allocator);
        vk.vkDestroyDevice(device, nullptr);
    }
    if (messenger) instance_api.vkDestroyDebugUtilsMessengerEXT(instance, messenger, nullptr);
    if (instance) instance_api.vkDestroyInstance(instance, nullptr);
}

} // namespace runes::vulkan::detail

namespace runes::vulkan {
InitializationTimings initialization_timings(const Device &device) {
    auto impl = std::dynamic_pointer_cast<detail::VulkanDevice>(device.implementation());
    return impl ? impl->native->initialization : InitializationTimings{};
}

std::expected<Device, Error> create_device(DeviceOptions options) {
    using namespace detail;
    try {
        auto last = std::chrono::steady_clock::now();
        auto n = std::make_shared<NativeDevice>();
        n->initialization.reserve(16);
        bool labels{};
        auto stage = [&](const char *name) {
            const auto now = std::chrono::steady_clock::now();
            n->initialization.emplace_back(name, std::chrono::duration<double, std::milli>(now - last).count());
            last = now;
        };
        {
            std::scoped_lock loader_lock{loader_mutex()};
            stage("loader_lock");
            static const VkResult initialized = volkInitialize();
            if (initialized != VK_SUCCESS)
                return std::unexpected(error("Vulkan loader is unavailable", ErrorCode::backend_unavailable));
            if (volkGetInstanceVersion() < VK_API_VERSION_1_3)
                return std::unexpected(error("Vulkan 1.3 loader is required", ErrorCode::backend_unavailable));
            stage("loader");
            std::uint32_t count{};
            std::vector<VkExtensionProperties> available;
            if (options.enable_presentation || options.validation || kernel_profiling_enabled()) {
                check(vkEnumerateInstanceExtensionProperties(nullptr, &count, nullptr), "enumerate instance extensions");
                available.resize(count);
                check(vkEnumerateInstanceExtensionProperties(nullptr, &count, available.data()),
                      "enumerate instance extensions");
            }
            std::vector<const char *> extensions;
            for (const char *e :
                 {"VK_KHR_surface", "VK_KHR_win32_surface", "VK_KHR_xlib_surface", "VK_KHR_wayland_surface"})
                if (options.enable_presentation && has(available, e)) extensions.push_back(e);
            const char *layer = "VK_LAYER_KHRONOS_validation";
            labels = kernel_profiling_enabled() && has(available, VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
            if (labels && !options.validation) extensions.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
            if (options.validation) {
                check(vkEnumerateInstanceLayerProperties(&count, nullptr), "enumerate validation layers");
                std::vector<VkLayerProperties> layers(count);
                check(vkEnumerateInstanceLayerProperties(&count, layers.data()), "enumerate validation layers");
                if (!std::any_of(layers.begin(), layers.end(),
                                 [&](auto &l) { return std::strcmp(l.layerName, layer) == 0; }))
                    return std::unexpected(error("VK_LAYER_KHRONOS_validation was requested but is not installed",
                                                 ErrorCode::unsupported));
                if (!has(available, VK_EXT_DEBUG_UTILS_EXTENSION_NAME))
                    return std::unexpected(error("Vulkan debug utils are unavailable", ErrorCode::unsupported));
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
            stage("instance_extensions");
            const auto created = vkCreateInstance(&create, nullptr, &n->instance);
            stage("create_instance");
            if (created == VK_ERROR_INCOMPATIBLE_DRIVER)
                return std::unexpected(
                    error("no compatible Vulkan driver is installed", ErrorCode::backend_unavailable));
            check(created, "create instance");
            volkLoadInstanceTable(&n->instance_api, n->instance);
            // Installed volk libraries may have been built without WSI platform
            // defines. Load the selected platform entry points explicitly.
#ifdef VK_USE_PLATFORM_WIN32_KHR
            if (options.enable_presentation && has(available, VK_KHR_WIN32_SURFACE_EXTENSION_NAME)) {
                n->instance_api.vkCreateWin32SurfaceKHR = reinterpret_cast<PFN_vkCreateWin32SurfaceKHR>(
                    vkGetInstanceProcAddr(n->instance, "vkCreateWin32SurfaceKHR"));
                n->instance_api.vkGetPhysicalDeviceWin32PresentationSupportKHR =
                    reinterpret_cast<PFN_vkGetPhysicalDeviceWin32PresentationSupportKHR>(
                        vkGetInstanceProcAddr(n->instance, "vkGetPhysicalDeviceWin32PresentationSupportKHR"));
            }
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
            debug.messageSeverity =
                VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT;
            debug.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
                                VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT |
                                VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT;
            debug.pfnUserCallback = validation;
            debug.pUserData = n.get();
            check(n->instance_api.vkCreateDebugUtilsMessengerEXT(n->instance, &debug, nullptr, &n->messenger),
                  "create validation messenger");
        }
        stage("instance_functions");
        std::uint32_t count{};
        check(n->instance_api.vkEnumeratePhysicalDevices(n->instance, &count, nullptr), "enumerate GPUs");
        std::vector<VkPhysicalDevice> devices(count);
        check(n->instance_api.vkEnumeratePhysicalDevices(n->instance, &count, devices.data()), "enumerate GPUs");
        stage("enumerate_physical_devices");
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
                return std::unexpected(error("Vulkan device index is out of range", ErrorCode::invalid_binding));
            order = {*options.device_index};
        }
        for (auto index : order) {
            VkPhysicalDeviceProperties properties{};
            n->instance_api.vkGetPhysicalDeviceProperties(devices[index], &properties);
            if (properties.apiVersion < VK_API_VERSION_1_3) continue;
            VkPhysicalDeviceVulkan13Features f13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
            VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
            f12.pNext = &f13;
            VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
            f2.pNext = &f12;
            n->instance_api.vkGetPhysicalDeviceFeatures2(devices[index], &f2);
            if (!f12.timelineSemaphore || !f13.synchronization2 || !f13.dynamicRendering || !f13.maintenance4) continue;
            n->instance_api.vkGetPhysicalDeviceQueueFamilyProperties(devices[index], &count, nullptr);
            std::vector<VkQueueFamilyProperties> families(count);
            n->instance_api.vkGetPhysicalDeviceQueueFamilyProperties(devices[index], &count, families.data());
            auto family = std::find_if(families.begin(), families.end(), [](auto &q) {
                return q.queueCount && (q.queueFlags & (VK_QUEUE_COMPUTE_BIT | VK_QUEUE_GRAPHICS_BIT)) ==
                                           (VK_QUEUE_COMPUTE_BIT | VK_QUEUE_GRAPHICS_BIT);
            });
            if (family == families.end()) continue;
            n->capabilities.texture_tables.supported = f12.shaderSampledImageArrayNonUniformIndexing;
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
        stage("select_device_and_queues");
        // These Vulkan 1.2 core properties have no feature-enable bits. Strict
        // SPIR-V modules validate them before creating a shader module.
        VkPhysicalDeviceProperties2 float_properties{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
        float_properties.pNext = &n->float_controls;
        n->instance_api.vkGetPhysicalDeviceProperties2(n->physical, &float_properties);
        check(n->instance_api.vkEnumerateDeviceExtensionProperties(n->physical, nullptr, &count, nullptr),
              "enumerate device extensions");
        std::vector<VkExtensionProperties> available(count);
        check(n->instance_api.vkEnumerateDeviceExtensionProperties(n->physical, nullptr, &count, available.data()),
              "enumerate device extensions");
        n->swapchain_supported = options.enable_presentation && has(available, VK_KHR_SWAPCHAIN_EXTENSION_NAME);
        std::vector<const char *> device_extensions;
        if (n->swapchain_supported) device_extensions.push_back(VK_KHR_SWAPCHAIN_EXTENSION_NAME);
        // Existing graphics/compute creation does no optional capability work.
        // Explicit opt-in may query here because feature bits must precede
        // vkCreateDevice; ordinary discovery is lazy in extension().
        std::unique_ptr<OptionalComputeFeatures> compute_features;
        if (options.enable_optional_compute_features)
            compute_features = std::make_unique<OptionalComputeFeatures>(*n, available, true);
        stage("features_and_extensions");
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
            n->ray_tracing =
                supported12.bufferDeviceAddress && acceleration_features.accelerationStructure && ray_features.rayQuery;
            if (n->ray_tracing) {
                device_extensions.insert(device_extensions.end(),
                                         {VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME, VK_KHR_RAY_QUERY_EXTENSION_NAME,
                                          VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME});
            }
        }
#endif
        stage("ray_tracing");
        acceleration_features = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR};
        ray_features = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR};
        VkPhysicalDeviceVulkan13Features f13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
        f13.synchronization2 = f13.dynamicRendering = f13.maintenance4 = VK_TRUE;
        VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
        f12.pNext = &f13;
        f12.timelineSemaphore = VK_TRUE;
        const bool texture_tables = n->capabilities.texture_tables.supported;
        f12.shaderSampledImageArrayNonUniformIndexing = texture_tables;
        VkPhysicalDeviceVulkan11Features f11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
        f11.pNext = &f12;
        if (n->ray_tracing) {
            f12.bufferDeviceAddress = VK_TRUE;
            f13.pNext = &acceleration_features;
            acceleration_features.accelerationStructure = VK_TRUE;
            acceleration_features.pNext = &ray_features;
            ray_features.rayQuery = VK_TRUE;
        }
        float priority = 1;
        std::vector<VkDeviceQueueCreateInfo> queues;
        // Streams and interop use the primary family. Only presentation may
        // need another family, selected when the actual surface is available.
        const auto needs_queue = [&](unsigned k) {
            if (k == n->family) return true;
            if (!n->swapchain_supported) return false;
#ifdef VK_USE_PLATFORM_WIN32_KHR
            // Win32 can rule out families before a window exists. Xlib and
            // Wayland need a display connection, so retain all candidates.
            if (auto supports = n->instance_api.vkGetPhysicalDeviceWin32PresentationSupportKHR)
                return supports(n->physical, k) == VK_TRUE;
#endif
            return true;
        };
        for (unsigned k = 0; k < n->families.size(); ++k) {
            if (!n->families[k].queueCount || !needs_queue(k)) continue;
            VkDeviceQueueCreateInfo q{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
            q.queueFamilyIndex = k;
            q.queueCount = 1;
            q.pQueuePriorities = &priority;
            queues.push_back(q);
        }
        VkDeviceCreateInfo create{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
        create.pNext = options.enable_optional_compute_features ? static_cast<void *>(&f11) : static_cast<void *>(&f12);
        VkPhysicalDeviceFeatures supported{};
        n->instance_api.vkGetPhysicalDeviceFeatures(n->physical, &supported);
        VkPhysicalDeviceFeatures enabled{};
        enabled.vertexPipelineStoresAndAtomics = supported.vertexPipelineStoresAndAtomics;
        enabled.fragmentStoresAndAtomics = supported.fragmentStoresAndAtomics;
        if (compute_features) compute_features->enable(f11, f12, f13, enabled, device_extensions, n->compute_features);
        // IR and SPIR-V reuse does not require the optional pipeline binary extension.
        stage("queue_and_feature_setup");
        auto cache = options.shader_cache.with_fallback(options.pipeline_cache_directory);
        if (!cache.directory.empty() && cache.max_bytes) n->pipeline_cache.emplace(std::move(cache), ".rnvk");
        VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR executable{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR};
        const auto *stats = std::getenv("RUNES_VULKAN_PIPELINE_STATS");
        if (kernel_profiling_enabled() && stats && std::string_view{stats} == "1" &&
            has(available, VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME)) {
            VkPhysicalDeviceFeatures2 query{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
            query.pNext = &executable;
            n->instance_api.vkGetPhysicalDeviceFeatures2(n->physical, &query);
            if (executable.pipelineExecutableInfo) {
                device_extensions.push_back(VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME);
                executable.pNext = f13.pNext;
                f13.pNext = &executable;
                n->capture_statistics = true;
            }
        }
#ifdef VK_KHR_pipeline_binary
        VkPhysicalDeviceMaintenance5FeaturesKHR maintenance{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_5_FEATURES_KHR};
        VkPhysicalDevicePipelineBinaryFeaturesKHR binary{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_BINARY_FEATURES_KHR};
        // A profiling pipeline needs fresh compiler statistics. Keep the
        // ordinary binary cache unchanged and still reuse IR and SPIR-V.
        if (!n->capture_statistics && n->pipeline_cache && has(available, VK_KHR_MAINTENANCE_5_EXTENSION_NAME) &&
            has(available, VK_KHR_PIPELINE_BINARY_EXTENSION_NAME)) {
            VkPhysicalDeviceFeatures2 features{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
            features.pNext = &maintenance;
            maintenance.pNext = &binary;
            n->instance_api.vkGetPhysicalDeviceFeatures2(n->physical, &features);
            if (maintenance.maintenance5 && binary.pipelineBinaries) {
                device_extensions.push_back(VK_KHR_MAINTENANCE_5_EXTENSION_NAME);
                device_extensions.push_back(VK_KHR_PIPELINE_BINARY_EXTENSION_NAME);
                binary.pNext = f13.pNext;
                f13.pNext = &maintenance;
                n->pipeline_binary_enabled = true;
            }
        }
#endif
        stage("pipeline_cache");
        n->vertex_stores = enabled.vertexPipelineStoresAndAtomics;
        n->fragment_stores = enabled.fragmentStoresAndAtomics;
        create.pEnabledFeatures = &enabled;
        create.queueCreateInfoCount = static_cast<unsigned>(queues.size());
        create.pQueueCreateInfos = queues.data();
        create.enabledExtensionCount = static_cast<unsigned>(device_extensions.size());
        create.ppEnabledExtensionNames = device_extensions.data();
        check(n->instance_api.vkCreateDevice(n->physical, &create, nullptr, &n->device), "create logical device");
        stage("create_logical_device");
        n->compute_features_queried = options.enable_optional_compute_features;
        load_device_table(n->vk, n->device, n->instance_api.vkGetDeviceProcAddr);
        if (labels) {
            auto proc = n->instance_api.vkGetDeviceProcAddr;
            n->begin_label = reinterpret_cast<PFN_vkCmdBeginDebugUtilsLabelEXT>(proc(n->device, "vkCmdBeginDebugUtilsLabelEXT"));
            n->end_label = reinterpret_cast<PFN_vkCmdEndDebugUtilsLabelEXT>(proc(n->device, "vkCmdEndDebugUtilsLabelEXT"));
        }
        n->queues.resize(n->families.size());
        for (auto &q : queues) n->vk.vkGetDeviceQueue(n->device, q.queueFamilyIndex, 0, &n->queues[q.queueFamilyIndex]);
        stage("device_functions_and_queues");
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
        stage("vma");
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
                           .ray_tracing = n->ray_tracing,
                           .texture_tables = {texture_tables, texture_tables,
                              texture_tables ? std::min({l.maxPerStageDescriptorSampledImages,
                                                         l.maxDescriptorSetSampledImages, l.maxPerStageResources - 1u}) : 0u}};
        VkFormatProperties formats{};
        n->instance_api.vkGetPhysicalDeviceFormatProperties(n->physical, VK_FORMAT_R32G32B32A32_SFLOAT, &formats);
        n->linear_filter = (formats.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT) != 0;
        stage("capabilities");
        return Device{std::make_shared<VulkanDevice>(std::move(n))};
    } catch (const Failure &f) {
        return std::unexpected(f.error);
    } catch (const std::exception &e) {
        return std::unexpected(error(e.what(), ErrorCode::backend_unavailable));
    }
}
} // namespace runes::vulkan

namespace runes::vulkan::detail {

std::expected<std::shared_ptr<rhi::StreamImpl>, Error> VulkanDevice::create_stream() {
    try {
        return std::make_shared<VulkanStream>(native, device_id());
    } catch (const Failure &f) {
        return std::unexpected(f.error);
    }
}
std::expected<std::shared_ptr<rhi::DeviceExtension>, Error> VulkanDevice::extension(std::string_view name) {
    if (name == rhi::CooperativeMatmulDeviceImpl::extension_name)
        return create_cooperative_matmul_extension(std::static_pointer_cast<VulkanDevice>(shared_from_this()));
    if (name == rhi::ComputeFeaturesExtension::extension_name) {
        try {
            const std::lock_guard lock{native->compute_features_mutex};
            if (!native->compute_features_queried) {
                std::uint32_t count{};
                check(native->instance_api.vkEnumerateDeviceExtensionProperties(native->physical, nullptr, &count,
                                                                                nullptr),
                      "count compute-query extensions");
                std::vector<VkExtensionProperties> available(count);
                check(native->instance_api.vkEnumerateDeviceExtensionProperties(native->physical, nullptr, &count,
                                                                                available.data()),
                      "enumerate compute-query extensions");
                available.resize(count);
                // A failed explicit query must not leave a partial cached list.
                native->compute_features = {};
                OptionalComputeFeatures query(*native, available, false);
                native->compute_features_queried = true;
            }
            return std::make_shared<rhi::ComputeFeaturesExtension>(native->compute_features);
        } catch (const Failure &f) {
            return std::unexpected(f.error);
        } catch (const std::exception &e) {
            return std::unexpected(error(e.what()));
        }
    }
#ifdef RUNES_BACKEND_RAYTRACING
    if (name == "runes.raytracing") return create_raytracing_extension(shared_from_this());
#endif
#ifdef RUNES_BACKEND_GRAPHICS
    if (name == graphics::GraphicsDeviceImpl::extension_name) {
        return create_vulkan_raster_extension(shared_from_this());
    }
#endif
    return rhi::DeviceImpl::extension(name);
}

} // namespace runes::vulkan::detail
