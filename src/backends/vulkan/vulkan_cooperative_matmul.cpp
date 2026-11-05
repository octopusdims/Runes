#include "vulkan_device.hpp"
#include "vulkan_resource.hpp"
#include "vulkan_command_encoder.hpp"
#include <runes/runtime/rhi/cooperative_matmul.hpp>
#include <spirv-tools/libspirv.hpp>
#include <sstream>

namespace runes::vulkan {
namespace {
std::string matrix_source(CooperativeMatmulDesc d, CooperativeMatmulSelection tile) {
    std::ostringstream s;
    s << "OpCapability Shader\nOpCapability Float16\nOpCapability StorageBuffer16BitAccess\n"
         "OpCapability VulkanMemoryModel\nOpCapability CooperativeMatrixKHR\n"
         "OpExtension \"SPV_KHR_cooperative_matrix\"\nOpMemoryModel Logical Vulkan\n"
         "OpEntryPoint GLCompute %main \"main\" %group_id %a %b %output\n"
         "OpExecutionMode %main LocalSize "
      << tile.subgroup_size
      << " 1 1\n"
         "OpDecorate %group_id BuiltIn WorkgroupId\n"
         "OpDecorate %halves ArrayStride 2\nOpDecorate %floats ArrayStride 4\n"
         "OpDecorate %half_block Block\nOpMemberDecorate %half_block 0 Offset 0\n"
         "OpDecorate %float_block Block\nOpMemberDecorate %float_block 0 Offset 0\n"
         "OpDecorate %a DescriptorSet 0\nOpDecorate %a Binding 0\nOpDecorate %a NonWritable\n"
         "OpDecorate %b DescriptorSet 0\nOpDecorate %b Binding 1\nOpDecorate %b NonWritable\n"
         "OpDecorate %output DescriptorSet 0\nOpDecorate %output Binding 2\nOpDecorate %output NonReadable\n"
         "%void = OpTypeVoid\n%fn = OpTypeFunction %void\n%bool = OpTypeBool\n"
         "%uint = OpTypeInt 32 0\n%half = OpTypeFloat 16\n%float = OpTypeFloat 32\n"
         "%uint3 = OpTypeVector %uint 3\n%ptr_uint3 = OpTypePointer Input %uint3\n"
         "%group_id = OpVariable %ptr_uint3 Input\n"
         "%u0 = OpConstant %uint 0\n%u1 = OpConstant %uint 1\n%u2 = OpConstant %uint 2\n"
         "%scope = OpConstant %uint 3\n%f0 = OpConstant %float 0\n"
         "%M = OpConstant %uint "
      << d.m << "\n%N = OpConstant %uint " << d.n << "\n%K = OpConstant %uint " << d.k
      << "\n"
         "%TM = OpConstant %uint "
      << tile.tile_m << "\n%TN = OpConstant %uint " << tile.tile_n << "\n%TK = OpConstant %uint " << tile.tile_k
      << "\n"
         "%halves = OpTypeRuntimeArray %half\n%floats = OpTypeRuntimeArray %float\n"
         "%half_block = OpTypeStruct %halves\n%float_block = OpTypeStruct %floats\n"
         "%ptr_half_block = OpTypePointer StorageBuffer %half_block\n"
         "%ptr_float_block = OpTypePointer StorageBuffer %float_block\n"
         "%ptr_half = OpTypePointer StorageBuffer %half\n%ptr_float = OpTypePointer StorageBuffer %float\n"
         "%a = OpVariable %ptr_half_block StorageBuffer\n%b = OpVariable %ptr_half_block StorageBuffer\n"
         "%output = OpVariable %ptr_float_block StorageBuffer\n"
         "%mat_a = OpTypeCooperativeMatrixKHR %half %scope %TM %TK %u0\n"
         "%mat_b = OpTypeCooperativeMatrixKHR %half %scope %TK %TN %u1\n"
         "%mat_c = OpTypeCooperativeMatrixKHR %float %scope %TM %TN %u2\n"
         "%zero = OpConstantComposite %mat_c %f0\n"
         "%main = OpFunction %void None %fn\n%entry = OpLabel\n"
         "%group = OpLoad %uint3 %group_id\n%gx = OpCompositeExtract %uint %group 0\n"
         "%gy = OpCompositeExtract %uint %group 1\n%row = OpIMul %uint %gy %TM\n"
         "%col = OpIMul %uint %gx %TN\n%arow = OpIMul %uint %row %K\n"
         "%orow = OpIMul %uint %row %N\n%oi = OpIAdd %uint %orow %col\nOpBranch %loop\n"
         "%loop = OpLabel\n%k = OpPhi %uint %u0 %entry %knext %continue\n"
         "%acc = OpPhi %mat_c %zero %entry %next %continue\n"
         "%condition = OpULessThan %bool %k %K\nOpLoopMerge %merge %continue None\n"
         "OpBranchConditional %condition %body %merge\n%body = OpLabel\n"
         "%ai = OpIAdd %uint %arow %k\n%bk = OpIMul %uint %k %N\n%bi = OpIAdd %uint %bk %col\n"
         "%ap = OpAccessChain %ptr_half %a %u0 %ai\n%bp = OpAccessChain %ptr_half %b %u0 %bi\n"
         "%av = OpCooperativeMatrixLoadKHR %mat_a %ap %u0 %K\n"
         "%bv = OpCooperativeMatrixLoadKHR %mat_b %bp %u0 %N\n"
         "%next = OpCooperativeMatrixMulAddKHR %mat_c %av %bv %acc\n"
         "OpBranch %continue\n%continue = OpLabel\n%knext = OpIAdd %uint %k %TK\nOpBranch %loop\n"
         "%merge = OpLabel\n%op = OpAccessChain %ptr_float %output %u0 %oi\n"
         "OpCooperativeMatrixStoreKHR %op %acc %u0 %N\nOpReturn\nOpFunctionEnd\n";
    return s.str();
}
class MatrixPipeline;
class MatrixCommand final : public detail::ExtensionCommand {
  public:
    std::shared_ptr<MatrixPipeline> pipeline;
    std::shared_ptr<VulkanBuffer> a, b, output;
    std::vector<detail::ResourceUsage> resource_usages() const override {
        return {{a, runes::ResourceAccess::read, detail::PipelineStage::compute},
                {b, runes::ResourceAccess::read, detail::PipelineStage::compute},
                {output, runes::ResourceAccess::write, detail::PipelineStage::compute}};
    }
    std::expected<void, Error> validate(DeviceId device) const override;
    std::expected<void, Error> encode(const detail::NativeCommandContext &context) const override;
};
class MatrixPipeline final : public detail::CooperativeMatmulImpl, public std::enable_shared_from_this<MatrixPipeline> {
  public:
    std::shared_ptr<NativeDevice> native;
    VkShaderModule module{};
    VkDescriptorSetLayout set_layout{};
    VkPipelineLayout layout{};
    VkPipeline pipeline{};
    ~MatrixPipeline() override {
        if (pipeline) native->vk.vkDestroyPipeline(native->device, pipeline, nullptr);
        if (layout) native->vk.vkDestroyPipelineLayout(native->device, layout, nullptr);
        if (set_layout) native->vk.vkDestroyDescriptorSetLayout(native->device, set_layout, nullptr);
        if (module) native->vk.vkDestroyShaderModule(native->device, module, nullptr);
    }
    std::expected<std::shared_ptr<detail::ExtensionCommand>, Error>
    command(std::shared_ptr<detail::BufferState> a, std::shared_ptr<detail::BufferState> b,
            std::shared_ptr<detail::BufferState> out) override {
        auto result = std::make_shared<MatrixCommand>();
        result->pipeline = shared_from_this();
        result->a = std::dynamic_pointer_cast<VulkanBuffer>(a);
        result->b = std::dynamic_pointer_cast<VulkanBuffer>(b);
        result->output = std::dynamic_pointer_cast<VulkanBuffer>(out);
        if (auto valid = result->validate(device_id); !valid) return std::unexpected(valid.error());
        return result;
    }
};
std::expected<void, Error> MatrixCommand::validate(DeviceId device) const {
    if (!pipeline || device != pipeline->device_id || !a || !b || !output)
        return std::unexpected(error("invalid Vulkan matrix command", ErrorCode::invalid_binding));
    return detail::validate_cooperative_matmul_buffers(pipeline->descriptor, device, a, b, output);
}
std::expected<void, Error> MatrixCommand::encode(const detail::NativeCommandContext &context) const {
    if (context.backend != detail::BackendKind::vulkan || !context.backend_context)
        return std::unexpected(error("native matrix command requires Vulkan", ErrorCode::unsupported));
    if (auto valid = validate(context.device_id); !valid) return valid;
    auto &encoder = *static_cast<VulkanCommandEncoder *>(context.backend_context);
    auto &n = encoder.native();
    encoder.buffer(*a, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_READ_BIT);
    encoder.buffer(*b, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_READ_BIT);
    encoder.buffer(*output, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_WRITE_BIT);
    const VkDescriptorPoolSize size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 3};
    auto set = encoder.work.context->allocate_descriptors(pipeline->set_layout, {&size, 1});
    const auto &d = pipeline->descriptor;
    const std::array<VkDescriptorBufferInfo, 3> buffers{{{a->buffer, 0, VkDeviceSize(d.m) * d.k * 2},
                                                         {b->buffer, 0, VkDeviceSize(d.k) * d.n * 2},
                                                         {output->buffer, 0, VkDeviceSize(d.m) * d.n * 4}}};
    std::array<VkWriteDescriptorSet, 3> writes{};
    for (unsigned i = 0; i < writes.size(); ++i) {
        writes[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        writes[i].dstSet = set;
        writes[i].dstBinding = i;
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].pBufferInfo = &buffers[i];
    }
    n.vk.vkUpdateDescriptorSets(n.device, unsigned(writes.size()), writes.data(), 0, nullptr);
    n.vk.vkCmdBindPipeline(encoder.cb(), VK_PIPELINE_BIND_POINT_COMPUTE, pipeline->pipeline);
    n.vk.vkCmdBindDescriptorSets(encoder.cb(), VK_PIPELINE_BIND_POINT_COMPUTE, pipeline->layout, 0, 1, &set, 0,
                                 nullptr);
    encoder.flush();
    n.vk.vkCmdDispatch(encoder.cb(), d.n / pipeline->selection.tile_n, d.m / pipeline->selection.tile_m, 1);
    return {};
}

class MatrixDevice final : public detail::CooperativeMatmulDeviceImpl {
    std::shared_ptr<VulkanDevice> _owner;

  public:
    explicit MatrixDevice(std::shared_ptr<VulkanDevice> owner) : _owner{std::move(owner)} {}
    std::expected<std::shared_ptr<detail::CooperativeMatmulImpl>, Error> prepare(CooperativeMatmulDesc d) override {
        try {
            auto queried = query_compute_features(Device{_owner});
            if (!queried) return std::unexpected(queried.error());
            const auto &f = *queried;
            if (!f.cooperative_matrix.multiply_add.enabled || !f.cooperative_matrix.compute_stage ||
                !f.cooperative_matrix.vulkan_memory_model.enabled || !f.precision.float16_arithmetic.enabled ||
                !f.precision.storage_buffer_16bit.enabled || !f.subgroup.size_control.enabled ||
                !f.subgroup.full_subgroups.enabled)
                return std::unexpected(error("Vulkan native matrix requires enabled KHR matrix, Vulkan memory model, "
                                             "FP16 arithmetic/storage and full controlled subgroups",
                                             ErrorCode::unsupported));
            const auto mode =
                std::find_if(f.cooperative_matrix.modes.begin(), f.cooperative_matrix.modes.end(), [&](const auto &m) {
                    return m.a == MatrixComponent::float16 && m.b == MatrixComponent::float16 &&
                           m.accumulator == MatrixComponent::float32 && m.result == MatrixComponent::float32 &&
                           m.scope == MatrixScope::subgroup && !m.saturating_accumulation && m.m && m.n && m.k &&
                           d.m % m.m == 0 && d.n % m.n == 0 && d.k % m.k == 0;
                });
            if (mode == f.cooperative_matrix.modes.end())
                return std::unexpected(error("no complete enabled FP16/FP32 cooperative matrix tile matches the shape",
                                             ErrorCode::unsupported));
            auto &n = *_owner->native;
            const auto &limits = n.properties.limits;
            if (d.n / mode->n > limits.maxComputeWorkGroupCount[0] ||
                d.m / mode->m > limits.maxComputeWorkGroupCount[1] ||
                VkDeviceSize(d.m) * d.k * 2 > limits.maxStorageBufferRange ||
                VkDeviceSize(d.k) * d.n * 2 > limits.maxStorageBufferRange ||
                VkDeviceSize(d.m) * d.n * 4 > limits.maxStorageBufferRange)
                return std::unexpected(
                    error("native matrix shape exceeds Vulkan dispatch/buffer limits", ErrorCode::unsupported));
            auto result = std::make_shared<MatrixPipeline>();
            result->native = _owner->native;
            result->device_id = _owner->device_id();
            result->descriptor = d;
            result->selection = {.backend = CooperativeMatmulBackend::vulkan_cooperative,
                                 .tile_m = mode->m,
                                 .tile_n = mode->n,
                                 .tile_k = mode->k,
                                 .subgroup_size = f.subgroup.default_size};
            result->generated_source = matrix_source(d, result->selection);
            spvtools::SpirvTools tools{SPV_ENV_VULKAN_1_3};
            std::string diagnostic;
            tools.SetMessageConsumer(
                [&](spv_message_level_t, const char *, const spv_position_t &at, const char *message) {
                    diagnostic += std::to_string(at.line) + ": " + message + '\n';
                });
            std::vector<std::uint32_t> binary;
            if (!tools.Assemble(result->generated_source, &binary) || !tools.Validate(binary))
                return std::unexpected(Error{.code = ErrorCode::compilation_failed,
                                             .message = "native cooperative SPIR-V validation failed: " + diagnostic,
                                             .generated_source = result->generated_source});
            VkShaderModuleCreateInfo module{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
            module.codeSize = binary.size() * sizeof(std::uint32_t);
            module.pCode = binary.data();
            check(n.vk.vkCreateShaderModule(n.device, &module, nullptr, &result->module),
                  "create native matrix module");
            std::array<VkDescriptorSetLayoutBinding, 3> bindings{};
            for (unsigned i = 0; i < bindings.size(); ++i)
                bindings[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
            VkDescriptorSetLayoutCreateInfo set{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
            set.bindingCount = unsigned(bindings.size());
            set.pBindings = bindings.data();
            check(n.vk.vkCreateDescriptorSetLayout(n.device, &set, nullptr, &result->set_layout),
                  "create native matrix bindings");
            VkPipelineLayoutCreateInfo layout{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
            layout.setLayoutCount = 1;
            layout.pSetLayouts = &result->set_layout;
            check(n.vk.vkCreatePipelineLayout(n.device, &layout, nullptr, &result->layout),
                  "create native matrix layout");
            VkPipelineShaderStageRequiredSubgroupSizeCreateInfo subgroup{
                VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO};
            subgroup.requiredSubgroupSize = result->selection.subgroup_size;
            VkComputePipelineCreateInfo create{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
            create.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
            create.stage.pNext = &subgroup;
            create.stage.flags = VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT;
            create.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
            create.stage.module = result->module;
            create.stage.pName = "main";
            create.layout = result->layout;
            check(n.vk.vkCreateComputePipelines(n.device, VK_NULL_HANDLE, 1, &create, nullptr, &result->pipeline),
                  "create native cooperative matrix pipeline");
            return result;
        } catch (const Failure &failure) {
            return std::unexpected(failure.error);
        }
    }
};
} // namespace
std::expected<std::shared_ptr<detail::DeviceExtension>, Error>
create_cooperative_matmul_extension(const std::shared_ptr<VulkanDevice> &owner) {
    return std::make_shared<MatrixDevice>(owner);
}
} // namespace runes::vulkan
