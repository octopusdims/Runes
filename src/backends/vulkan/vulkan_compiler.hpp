#pragma once

#include "vulkan_device.hpp"
#include <runes/codegen/spirv.hpp>
#include <array>
#include <map>

namespace runes::vulkan::detail {

struct ShaderModule {
    std::shared_ptr<NativeDevice> native;
    VkShaderModule module{};
    VkDescriptorSetLayout set_layout{};
    codegen::SpirvArtifact artifact;
    std::vector<VkDescriptorPoolSize> descriptor_sizes;
    std::uint32_t matrix_subgroup_size{};
    ~ShaderModule();
};
std::shared_ptr<ShaderModule> create_module(std::shared_ptr<NativeDevice> native, codegen::SpirvArtifact artifact);
VkDescriptorType descriptor_type(codegen::SpirvResourceKind kind);
struct VulkanProgram {
    std::shared_ptr<ShaderModule> shader;
    VkPipelineLayout layout{};
    VkPipeline pipeline{};
    bool has_statistics{};
    ~VulkanProgram();
    void specialize(ThreadgroupSize block_size, CompilationDiagnostics *diagnostics);
};
struct VulkanPipeline final : rhi::PipelineImpl {
    using rhi::PipelineImpl::PipelineImpl;
    std::shared_ptr<VulkanProgram> program;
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

} // namespace runes::vulkan::detail
