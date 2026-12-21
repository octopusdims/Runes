#pragma once

#include "vulkan_common.hpp"
#include "vulkan_cache_budget.hpp"
#include "core/recent_programs.hpp"
#include <runes/backends/vulkan.hpp>
#include <runes/runtime/compute_features.hpp>
#include <runes/runtime/rhi/device_interface.hpp>
#include <atomic>
#include <map>
#include <tuple>

namespace runes::vulkan::detail {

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
    std::filesystem::path pipeline_cache_directory;
    PipelineCacheBudget pipeline_cache_budget;
    VkPhysicalDeviceAccelerationStructurePropertiesKHR acceleration_limits{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_PROPERTIES_KHR};
    std::atomic<bool> lost{false};
    std::atomic<unsigned> validation_errors{0};
    // Covers all VkQueue access and committed image layouts, including presentation.
    std::recursive_mutex submit_mutex;
    ~NativeDevice();
};

struct ShaderModule;
struct VulkanPipeline;
struct VulkanProgram;

class VulkanDevice final : public rhi::DeviceImpl {
    using ShaderKey = std::tuple<std::uint64_t, std::uint64_t, bool, bool, bool>;
    runes::detail::CompileCache<ShaderKey, std::shared_ptr<ShaderModule>> _modules;
    runes::detail::RecentPrograms<std::pair<ShaderKey, ThreadgroupSize>, VulkanProgram, VulkanPipeline> _recent;
    std::expected<std::shared_ptr<ShaderModule>, Error> compile_module(const rhi::ComputeCompileRequest &request);

  public:
    std::shared_ptr<NativeDevice> native;
#if defined(RUNES_ENABLE_NATIVE_INTEROP)
    std::mutex interop_mutex;
    std::shared_ptr<VulkanInteropRegistry> interop_registry;
#endif
    explicit VulkanDevice(std::shared_ptr<NativeDevice> n) : native{std::move(n)} {}
    rhi::BackendKind kind() const noexcept override { return rhi::BackendKind::vulkan; }
    std::string name() const override { return "Vulkan: " + std::string{native->properties.deviceName}; }
    DeviceCapabilities capabilities() const noexcept override { return native->capabilities; }
    void *native_handle() const noexcept override { return native->device; }
    std::expected<std::shared_ptr<rhi::DeviceExtension>, Error> extension(std::string_view name) override;
    std::shared_ptr<rhi::BufferState> create_buffer(rhi::BufferDesc desc) override;
    std::shared_ptr<rhi::TextureState> create_texture(rhi::TextureDesc desc) override;
    std::shared_ptr<rhi::SamplerState> create_sampler(rhi::Filter f, rhi::AddressMode u, rhi::AddressMode v) override;
    std::shared_ptr<rhi::SamplerState> create_mip_sampler(rhi::Filter f, rhi::AddressMode u, rhi::AddressMode v,
                                                         rhi::Filter mip) override;
    std::expected<std::shared_ptr<rhi::StreamImpl>, Error> create_stream() override;
    std::expected<std::shared_ptr<rhi::Completion>, Error> create_completion_source() override;

    std::expected<std::shared_ptr<rhi::SwapchainImpl>, Error> create_swapchain(NativeSurface surface,
                                                                               SwapchainOptions options) override;

  protected:
    std::expected<std::shared_ptr<rhi::PipelineImpl>, Error> compile_impl(const rhi::ComputeCompileRequest &request) override;
};

} // namespace runes::vulkan::detail
