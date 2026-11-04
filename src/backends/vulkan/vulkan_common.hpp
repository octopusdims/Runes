#pragma once

#include <runes/runtime/diagnostics.hpp>

#ifndef VK_NO_PROTOTYPES
#define VK_NO_PROTOTYPES
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <volk.h>
#define VMA_NULLABLE
#define VMA_NOT_NULL
#include <vk_mem_alloc.h>
#ifdef DeviceCapabilities
#undef DeviceCapabilities
#endif
#ifdef Bool
#undef Bool
#endif
#include <runes/backends/vulkan.hpp>
#include <runes/runtime/compute_features.hpp>
#include <runes/codegen/spirv.hpp>
#include <runes/runtime/rhi/device_interface.hpp>
#include <array>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <functional>
#include <map>
#include <thread>
#include "vulkan_resource_state.hpp"

namespace runes::vulkan {

#if defined(RUNES_ENABLE_NATIVE_INTEROP)
struct VulkanInteropRegistry;
bool native_interop_callback_running() noexcept;
#endif

struct Failure : std::exception {
    Error error;
    explicit Failure(Error e) : error{std::move(e)} {}
    const char *what() const noexcept override { return error.message.c_str(); }
};
inline Error error(std::string message, ErrorCode code = ErrorCode::execution_failed) {
    return {.code = code, .message = std::move(message)};
}
inline void check(VkResult result, const char *operation) {
    if (result != VK_SUCCESS)
        throw Failure{error(std::string{operation} + " failed (VkResult " + std::to_string(result) + ')')};
}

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

struct VulkanBuffer final : detail::BufferState {
    std::shared_ptr<NativeDevice> native;
    VkBuffer buffer{};
    VmaAllocation allocation{};
    VkDeviceSize allocation_size{};
    void *mapped{};
    // Borrowed imports retain their allocator without asking VMA to destroy it.
    bool owns_native{true};
    std::shared_ptr<void> external_owner;
    ResourceHistory history;
    ~VulkanBuffer() override;
    void *native_handle() const noexcept override {
        return is_immutable() ? nullptr : reinterpret_cast<void *>(buffer);
    }
};
struct VulkanTexture final : detail::TextureState {
    std::shared_ptr<NativeDevice> native;
    VkImage image{};
    VkImageView view{};
    VmaAllocation allocation{};
    VkFormat vk_format{VK_FORMAT_UNDEFINED};
    VkImageAspectFlags aspect{VK_IMAGE_ASPECT_COLOR_BIT};
    VkImageLayout layout{VK_IMAGE_LAYOUT_UNDEFINED}; // Protected by submit_mutex.
    ResourceHistory history;
    ~VulkanTexture() override;
    void *native_handle() const noexcept override { return reinterpret_cast<void *>(image); }
};
struct VulkanSampler final : detail::SamplerState {
    std::shared_ptr<NativeDevice> native;
    VkSampler sampler{};
    ~VulkanSampler() override;
    void *native_handle() const noexcept override { return reinterpret_cast<void *>(sampler); }
};

std::shared_ptr<VulkanBuffer> allocate_buffer(std::shared_ptr<NativeDevice> native, std::size_t size, bool host = false,
                                              VkBufferUsageFlags extra_usage = 0);
std::shared_ptr<VulkanTexture> allocate_texture(std::shared_ptr<NativeDevice> native, detail::TextureDesc desc);

struct ShaderModule {
    std::shared_ptr<NativeDevice> native;
    VkShaderModule module{};
    VkDescriptorSetLayout set_layout{};
    codegen::SpirvArtifact artifact;
    std::vector<VkDescriptorPoolSize> descriptor_sizes;
    ~ShaderModule();
};
std::shared_ptr<ShaderModule> create_module(std::shared_ptr<NativeDevice> native, codegen::SpirvArtifact artifact);
VkDescriptorType descriptor_type(codegen::SpirvResourceKind kind);
struct VulkanPipeline final : detail::PipelineImpl {
    std::shared_ptr<ShaderModule> shader;
    VkPipelineLayout layout{};
    std::map<std::array<std::uint32_t, 3>, VkPipeline> variants;
    std::mutex mutex;
    std::uint32_t matrix_subgroup_size{};
    ~VulkanPipeline() override;
    VkPipeline specialize(ThreadgroupSize group, CompilationDiagnostics *diagnostics = nullptr);
};

struct RasterOptions {
    VkFormat color{VK_FORMAT_R32G32B32A32_SFLOAT};
    VkCullModeFlags cull{VK_CULL_MODE_NONE};
    VkFrontFace front{VK_FRONT_FACE_COUNTER_CLOCKWISE};
    bool blend{false}, depth{false}, depth_write{true}, allow_depth_attachment{false};
    VkCompareOp compare{VK_COMPARE_OP_LESS};
};
struct NativeRasterPipeline {
    std::shared_ptr<NativeDevice> native;
    std::shared_ptr<ShaderModule> vertex, fragment;
    VkPipelineLayout layout{};
    VkPipeline pipeline{};
    VkPipeline pipeline_with_depth{};
    ~NativeRasterPipeline();
};
std::shared_ptr<NativeRasterPipeline> create_raster_pipeline(std::shared_ptr<NativeDevice> native,
                                                             codegen::SpirvArtifact vertex,
                                                             codegen::SpirvArtifact fragment,
                                                             RasterOptions options = {});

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

struct Timeline {
    std::shared_ptr<NativeDevice> native;
    VkSemaphore semaphore{};
    bool owns_native{true};
    std::shared_ptr<void> external_owner;
    ~Timeline();
};
struct VulkanCompletion : detail::Completion {
    std::shared_ptr<Timeline> timeline;
    std::uint64_t value{};
};

struct PendingReadback {
    std::shared_ptr<VulkanBuffer> staging;
    std::shared_ptr<detail::ReadbackState> result;
};
// Native recording storage has a different lifetime from one submission's
// completion, dependencies and retained resources.
struct SubmissionContext {
    struct DescriptorPool {
        VkDescriptorPool pool{};
        std::vector<VkDescriptorPoolSize> sizes;
        std::uint32_t used_sets{};
    };
    std::shared_ptr<NativeDevice> native;
    VkCommandPool pool{};
    VkCommandBuffer command_buffer{};
    VkQueryPool queries{};
    std::vector<DescriptorPool> descriptor_pools;
    struct ParameterPage {
        std::shared_ptr<VulkanBuffer> buffer;
        std::size_t used{};
    };
    struct ParameterRange {
        std::shared_ptr<VulkanBuffer> buffer;
        VkDeviceSize offset{}, size{};
        bool pooled{};
    };
    // Distinct aligned ranges per dispatch; recycle only after the GPU wait.
    static constexpr std::size_t max_parameter_pages = 8;
    static constexpr std::size_t parameter_page_bytes = 65536;
    std::vector<ParameterPage> parameter_pages;
    std::size_t parameter_cursor{};
    struct TransferBuffer {
        std::shared_ptr<VulkanBuffer> buffer;
        bool used{};
    };
    // Private to one submission until its GPU work and host readbacks finish.
    // Bound both retained bytes and metadata after unusually busy submissions.
    static constexpr std::size_t max_transfer_bytes = 4u * 1024u * 1024u;
    static constexpr std::size_t max_transfer_buffers = 16;
    std::vector<TransferBuffer> transfer_buffers;
    std::size_t transfer_bytes{};
    explicit SubmissionContext(std::shared_ptr<NativeDevice> device) : native{std::move(device)} {}
    void initialize();
    void reset();
    VkDescriptorSet allocate_descriptors(VkDescriptorSetLayout layout, std::span<const VkDescriptorPoolSize> sizes);
    ParameterRange allocate_parameters(std::size_t bytes);
    ParameterRange allocate_transfer(std::size_t bytes);
    void flush_parameters();
    ~SubmissionContext();
};
struct NativeSubmission {
    std::shared_ptr<NativeDevice> native;
    detail::CommandList commands;
    std::unique_ptr<SubmissionContext> context;
    std::vector<std::shared_ptr<void>> retained;
    std::vector<PendingReadback> readbacks;
    std::vector<VkSemaphoreSubmitInfo> waits, signals;
    std::vector<std::function<void()>> after_submit;
    std::optional<Error> failure;
    std::shared_ptr<VulkanCompletion> completion;
    ~NativeSubmission();
};

// All state changes remain provisional until the command buffer is submitted.
class VulkanCommandEncoder {
    VulkanResourceTracker _resources;

  public:
    NativeSubmission &work;
    explicit VulkanCommandEncoder(NativeSubmission &w) : work{w} {}
    NativeDevice &native() { return *work.native; }
    VkCommandBuffer cb() const { return work.context->command_buffer; }
    void buffer(VulkanBuffer &b, VkPipelineStageFlags2 stage, VkAccessFlags2 access);
    void acquire(VulkanBuffer &b) { _resources.acquire(b); }
    void texture(VulkanTexture &t, VkImageLayout layout, VkPipelineStageFlags2 stage, VkAccessFlags2 access);
    void commit();
    void flush() { _resources.flush(native(), cb()); }
    VkDescriptorSet bind(const ShaderModule &shader, std::span<const detail::ResourceBinding> resources,
                         DispatchSize dispatch = {}, std::shared_ptr<detail::BufferState> vertices = {});
    void encode(const detail::RecordedCommand &command, DeviceId device);
    void retain(std::shared_ptr<void> resource) { work.retained.push_back(std::move(resource)); }
    std::shared_ptr<VulkanBuffer> staging(std::span<const std::byte> bytes);
    SubmissionContext::ParameterRange parameters(std::span<const std::byte> bytes);
};

class VulkanStream final : public detail::StreamImpl {
    struct Queue {
        std::mutex mutex;
        std::condition_variable changed;
        std::deque<std::shared_ptr<NativeSubmission>> pending;
        // Bound idle storage after a burst; in-flight contexts remain owned by
        // their submissions. The worker keeps this state alive through detach.
        static constexpr std::size_t max_idle_contexts = 8;
        // Fixed storage keeps recycling allocation-free.
        std::array<std::unique_ptr<SubmissionContext>, max_idle_contexts> idle;
        std::size_t idle_count{};
        bool stopping{false};
    };
    std::shared_ptr<NativeDevice> _native;
    std::shared_ptr<Timeline> _timeline;
    std::shared_ptr<Queue> _queue{std::make_shared<Queue>()};
    std::thread _worker;
    DeviceId _device;
    std::uint64_t _value{0};

  public:
    VulkanStream(std::shared_ptr<NativeDevice> native, DeviceId device);
    ~VulkanStream() override;
    std::expected<void, Error> validate_submission() const override;
    std::expected<std::shared_ptr<detail::Completion>, Error> enqueue_prepared(detail::CommandList commands) override;
};

} // namespace runes::vulkan
