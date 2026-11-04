#pragma once

#include "vulkan_common.hpp"
#include <runes/backends/vulkan.hpp>
#include <runes/runtime/compute_features.hpp>
#include <runes/runtime/rhi/device_interface.hpp>
#include <atomic>
#include <map>

namespace runes::vulkan {

#if defined(RUNES_ENABLE_NATIVE_INTEROP)
struct VulkanInteropRegistry;
bool native_interop_callback_running() noexcept;
#endif

struct NativeDevice {
    VkInstance instance{};
    VolkInstanceTable instance_api{};
    VkPhysicalDevice physical{};
    VkDevice device{};
    VolkDeviceTable vk{};
    VmaAllocator allocator{};
    VkDebugUtilsMessengerEXT messenger{};
    VkPhysicalDeviceProperties properties{};
    VkPhysicalDeviceFloatControlsProperties float_controls{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FLOAT_CONTROLS_PROPERTIES};
    std::vector<VkQueue> queues;
    std::vector<VkQueueFamilyProperties> families;
    std::uint32_t family{};
    DeviceCapabilities capabilities;
    std::mutex compute_features_mutex;
    bool compute_features_queried{false};
    ComputeFeatures compute_features;
    bool swapchain_supported{false};
    bool linear_filter{false};
    bool vertex_stores{false}, fragment_stores{false};
    bool ray_tracing{false};
    VkPhysicalDeviceAccelerationStructurePropertiesKHR acceleration_limits{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_PROPERTIES_KHR};
    std::atomic<bool> lost{false};
    std::atomic<unsigned> validation_errors{0};
    // Covers all VkQueue access and committed image layouts, including presentation.
    std::recursive_mutex submit_mutex;
    ~NativeDevice();
};

struct VulkanPipeline;

class VulkanDevice final : public detail::DeviceImpl {
    std::mutex _cache_mutex;
    std::map<std::pair<std::uint64_t, bool>, std::weak_ptr<VulkanPipeline>> _cache;

  public:
    std::shared_ptr<NativeDevice> native;
#if defined(RUNES_ENABLE_NATIVE_INTEROP)
    std::mutex interop_mutex;
    std::shared_ptr<VulkanInteropRegistry> interop_registry;
#endif
    explicit VulkanDevice(std::shared_ptr<NativeDevice> n) : native{std::move(n)} {}
    detail::BackendKind kind() const noexcept override { return detail::BackendKind::vulkan; }
    std::string name() const override { return "Vulkan: " + std::string{native->properties.deviceName}; }
    DeviceCapabilities capabilities() const noexcept override { return native->capabilities; }
    void *native_handle() const noexcept override { return native->device; }
    std::expected<std::shared_ptr<detail::DeviceExtension>, Error> extension(std::string_view name) override;
    std::shared_ptr<detail::BufferState> create_buffer(detail::BufferDesc desc) override;
    std::shared_ptr<detail::TextureState> create_texture(detail::TextureDesc desc) override;
    std::shared_ptr<detail::SamplerState> create_sampler(detail::Filter f, detail::AddressMode u,
                                                         detail::AddressMode v) override;
    std::expected<std::shared_ptr<detail::StreamImpl>, Error> create_stream() override;
    std::expected<std::shared_ptr<detail::Completion>, Error> create_completion_source() override;

    std::expected<std::shared_ptr<detail::SwapchainImpl>, Error> create_swapchain(NativeSurface surface,
                                                                                  SwapchainOptions options) override;

  protected:
    std::expected<std::shared_ptr<detail::PipelineImpl>, Error> compile_impl(std::shared_ptr<const ir::Function> f,
                                                                             CompileOptions options) override;
};

} // namespace runes::vulkan
