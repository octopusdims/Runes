#include <runes/compiler.hpp>
#include <runes/runtime/rhi/compute_features.hpp>
#include <runes/runtime/diagnostics.hpp>
#include "vulkan_device.hpp"
#include "core/program_encoding.hpp"
#include "codegen/compute_cache.hpp"
#include "vulkan_compiler.hpp"
#include "vulkan_pipeline_cache.hpp"
#include <algorithm>
#include <chrono>

namespace runes::vulkan::detail {
namespace {
void validate_pipeline_resources(const NativeDevice &native,
                                 std::initializer_list<const codegen::SpirvArtifact *> stages) {
    std::map<VkDescriptorType, std::size_t> counts;
    for (const auto *stage : stages) {
        for (const auto &binding : stage->parameters)
            if (binding.kind != codegen::SpirvResourceKind::value)
                counts[descriptor_type(binding.kind)] += std::max(1u, binding.texture_count);
        counts[VK_DESCRIPTOR_TYPE_STORAGE_BUFFER] += 1 + stage->vertices_binding.has_value();
    }
    const auto &limits = native.properties.limits;
    if (stages.size() > limits.maxBoundDescriptorSets ||
        counts[VK_DESCRIPTOR_TYPE_STORAGE_BUFFER] > limits.maxDescriptorSetStorageBuffers ||
        counts[VK_DESCRIPTOR_TYPE_STORAGE_IMAGE] > limits.maxDescriptorSetStorageImages ||
        counts[VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE] > limits.maxDescriptorSetSampledImages ||
        counts[VK_DESCRIPTOR_TYPE_SAMPLER] > limits.maxDescriptorSetSamplers)
        throw Failure{error("shader resources exceed Vulkan pipeline descriptor limits", ErrorCode::unsupported)};
    const auto accel_count = counts[VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR];
    if (accel_count &&
        (!native.ray_tracing || accel_count > native.ray_limits().maxDescriptorSetAccelerationStructures))
        throw Failure{error("ray tracing resources are unavailable or exceed device limits", ErrorCode::unsupported)};
    for (const auto *stage : stages) {
        const auto count = std::count_if(stage->parameters.begin(), stage->parameters.end(), [](const auto &binding) {
            return binding.kind == codegen::SpirvResourceKind::acceleration_structure;
        });
        if (count && count > native.ray_limits().maxPerStageDescriptorAccelerationStructures)
            throw Failure{error("ray tracing resources exceed per-stage limits", ErrorCode::unsupported)};
    }
}
} // namespace

NativeRasterPipeline::~NativeRasterPipeline() {
    if (pipeline_with_depth) native->vk.vkDestroyPipeline(native->device, pipeline_with_depth, nullptr);
    if (pipeline) native->vk.vkDestroyPipeline(native->device, pipeline, nullptr);
    if (layout) native->vk.vkDestroyPipelineLayout(native->device, layout, nullptr);
}
std::shared_ptr<NativeRasterPipeline> create_raster_pipeline(std::shared_ptr<NativeDevice> native,
                                                             codegen::SpirvArtifact vertex,
                                                             codegen::SpirvArtifact fragment, RasterOptions options) {
    validate_pipeline_resources(*native, {&vertex, &fragment});
    auto p = std::make_shared<NativeRasterPipeline>();
    p->native = std::move(native);
    p->vertex = create_module(p->native, std::move(vertex));
    p->fragment = create_module(p->native, std::move(fragment));
    VkDescriptorSetLayout sets[]{p->vertex->set_layout, p->fragment->set_layout};
    VkPipelineLayoutCreateInfo layout{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    layout.setLayoutCount = 2;
    layout.pSetLayouts = sets;
    check(p->native->vk.vkCreatePipelineLayout(p->native->device, &layout, nullptr, &p->layout),
          "create raster layout");
    VkPipelineShaderStageCreateInfo stages[2]{};
    for (auto &s : stages) {
        s.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        s.pName = "main";
    }
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = p->vertex->module;
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module = p->fragment->module;
    VkPipelineVertexInputStateCreateInfo vertices{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    VkPipelineInputAssemblyStateCreateInfo assembly{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
    assembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    VkPipelineViewportStateCreateInfo viewport{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
    viewport.viewportCount = viewport.scissorCount = 1;
    VkPipelineRasterizationStateCreateInfo raster{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    raster.polygonMode = VK_POLYGON_MODE_FILL;
    raster.lineWidth = 1;
    raster.cullMode = options.cull;
    raster.frontFace = options.front;
    VkPipelineMultisampleStateCreateInfo samples{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    samples.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    VkPipelineDepthStencilStateCreateInfo depth{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    depth.depthTestEnable = options.depth;
    depth.depthWriteEnable = options.depth && options.depth_write;
    depth.depthCompareOp = options.compare;
    VkPipelineColorBlendAttachmentState blend{};
    blend.colorWriteMask = 15;
    blend.blendEnable = options.blend;
    blend.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
    blend.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    blend.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
    blend.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    VkPipelineColorBlendStateCreateInfo colors{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    colors.attachmentCount = 1;
    colors.pAttachments = &blend;
    VkDynamicState states[]{VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dynamic{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
    dynamic.dynamicStateCount = 2;
    dynamic.pDynamicStates = states;
    VkPipelineRenderingCreateInfo rendering{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
    rendering.colorAttachmentCount = 1;
    rendering.pColorAttachmentFormats = &options.color;
    if (options.depth) rendering.depthAttachmentFormat = VK_FORMAT_D32_SFLOAT;
    VkGraphicsPipelineCreateInfo create{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
    create.pNext = &rendering;
    create.stageCount = 2;
    create.pStages = stages;
    create.pVertexInputState = &vertices;
    create.pInputAssemblyState = &assembly;
    create.pViewportState = &viewport;
    create.pRasterizationState = &raster;
    create.pMultisampleState = &samples;
    create.pDepthStencilState = &depth;
    create.pColorBlendState = &colors;
    create.pDynamicState = &dynamic;
    create.layout = p->layout;
    check(p->native->vk.vkCreateGraphicsPipelines(p->native->device, VK_NULL_HANDLE, 1, &create, nullptr, &p->pipeline),
          "create raster pipeline");
    if (options.allow_depth_attachment && !options.depth) {
        rendering.depthAttachmentFormat = VK_FORMAT_D32_SFLOAT;
        check(p->native->vk.vkCreateGraphicsPipelines(p->native->device, VK_NULL_HANDLE, 1, &create, nullptr,
                                                      &p->pipeline_with_depth),
              "create raster pipeline with depth attachment");
    }
    return p;
}
VkDescriptorType descriptor_type(codegen::SpirvResourceKind kind) {
    using K = codegen::SpirvResourceKind;
    switch (kind) {
    case K::storage_buffer:
        return VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    case K::sampled_image:
        return VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    case K::storage_image:
        return VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    case K::sampler:
        return VK_DESCRIPTOR_TYPE_SAMPLER;
    case K::acceleration_structure:
        return VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;
    case K::value:
        break;
    }
    return VK_DESCRIPTOR_TYPE_MAX_ENUM;
}
ShaderModule::~ShaderModule() {
    if (module) native->vk.vkDestroyShaderModule(native->device, module, nullptr);
    if (set_layout) native->vk.vkDestroyDescriptorSetLayout(native->device, set_layout, nullptr);
}
std::shared_ptr<ShaderModule> create_module(std::shared_ptr<NativeDevice> native, codegen::SpirvArtifact artifact) {
    if (artifact.uses_strict_float32 && !native->float_controls.shaderSignedZeroInfNanPreserveFloat32)
        throw Failure{
            error("strict FP32 shaders require Vulkan signed-zero/Inf/NaN preservation", ErrorCode::unsupported)};
    auto m = std::make_shared<ShaderModule>();
    m->native = std::move(native);
    m->artifact = std::move(artifact);
    std::vector<VkDescriptorSetLayoutBinding> bindings;
    bindings.reserve(m->artifact.parameters.size() + 2);
    const auto stage = m->artifact.entry == runes::EntryKind::compute  ? VK_SHADER_STAGE_COMPUTE_BIT
                       : m->artifact.entry == runes::EntryKind::vertex ? VK_SHADER_STAGE_VERTEX_BIT
                                                                       : VK_SHADER_STAGE_FRAGMENT_BIT;
    std::size_t descriptor_count = 0;
    auto append = [&](std::uint32_t slot, VkDescriptorType type, std::uint32_t count = 1) {
        bindings.push_back({slot, type, count, static_cast<VkShaderStageFlags>(stage), nullptr});
        descriptor_count += count;
    };
    for (auto &b : m->artifact.parameters) {
        if (b.texture_count && (!m->native->capabilities.texture_tables.enabled ||
                                b.texture_count > m->native->capabilities.texture_tables.max_count))
            throw Failure{error("non-uniform texture indexing unavailable or capacity exceeded", ErrorCode::unsupported)};
        if (b.kind != codegen::SpirvResourceKind::value)
            append(b.binding, descriptor_type(b.kind), std::max(1u, b.texture_count));
    }
    append(m->artifact.metadata_binding, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
    if (m->artifact.vertices_binding) append(*m->artifact.vertices_binding, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
    std::map<VkDescriptorType, unsigned> counts;
    for (const auto &b : bindings) counts[b.descriptorType] += b.descriptorCount;
    m->descriptor_sizes.reserve(counts.size());
    for (const auto &[type, count] : counts) m->descriptor_sizes.push_back({type, count});
    const auto &limits = m->native->properties.limits;
    const auto metadata_words = 4 + m->artifact.parameters.size() +
                                (m->artifact.uses_push_constants ? 0u : m->artifact.value_words);
    if (metadata_words > limits.maxStorageBufferRange / sizeof(std::uint32_t))
        throw Failure{error("shader metadata exceeds Vulkan storage buffer range", ErrorCode::unsupported)};
    for (const auto &b : m->artifact.parameters) {
        const bool writable =
            b.access != runes::ResourceAccess::read && (b.kind == codegen::SpirvResourceKind::storage_buffer ||
                                                        b.kind == codegen::SpirvResourceKind::storage_image);
        if (writable && ((m->artifact.entry == runes::EntryKind::vertex && !m->native->vertex_stores) ||
                         (m->artifact.entry == runes::EntryKind::fragment && !m->native->fragment_stores)))
            throw Failure{
                error("device does not support storage writes in this graphics stage", ErrorCode::unsupported)};
    }
    if (counts[VK_DESCRIPTOR_TYPE_STORAGE_BUFFER] > limits.maxPerStageDescriptorStorageBuffers ||
        counts[VK_DESCRIPTOR_TYPE_STORAGE_IMAGE] > limits.maxPerStageDescriptorStorageImages ||
        counts[VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE] > limits.maxPerStageDescriptorSampledImages ||
        counts[VK_DESCRIPTOR_TYPE_SAMPLER] > limits.maxPerStageDescriptorSamplers ||
        descriptor_count - counts[VK_DESCRIPTOR_TYPE_SAMPLER] +
                (m->artifact.entry == runes::EntryKind::fragment ? 1u : 0u) >
            limits.maxPerStageResources)
        throw Failure{error("shader resources exceed Vulkan per-stage descriptor limits", ErrorCode::unsupported)};
    VkDescriptorSetLayoutCreateInfo set{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    set.bindingCount = static_cast<unsigned>(bindings.size());
    set.pBindings = bindings.data();
    check(m->native->vk.vkCreateDescriptorSetLayout(m->native->device, &set, nullptr, &m->set_layout),
          "create descriptor layout");
    VkShaderModuleCreateInfo create{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    create.codeSize = m->artifact.words.size() * 4;
    create.pCode = m->artifact.words.data();
    check(m->native->vk.vkCreateShaderModule(m->native->device, &create, nullptr, &m->module), "create shader module");
    return m;
}
VulkanProgram::~VulkanProgram() {
    if (pipeline) shader->native->vk.vkDestroyPipeline(shader->native->device, pipeline, nullptr);
    if (layout) shader->native->vk.vkDestroyPipelineLayout(shader->native->device, layout, nullptr);
}
void VulkanProgram::specialize(ThreadgroupSize block_size, CompilationDiagnostics *diagnostics) {
    std::array<std::uint32_t, 3> key{block_size.x, block_size.y, block_size.z};
    const auto &ids = shader->artifact.local_size_specialization_ids;
    VkSpecializationMapEntry entries[]{{ids[0], 0, 4}, {ids[1], 4, 4}, {ids[2], 8, 4}};
    VkSpecializationInfo info{3, entries, sizeof(key), key.data()};
    VkComputePipelineCreateInfo create{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    create.layout = layout;
    create.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    create.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    create.stage.module = shader->module;
    create.stage.pName = "main";
    create.stage.pSpecializationInfo = &info;
    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo subgroup{
        VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO};
    if (shader->artifact.uses_tile_matmul) {
        subgroup.requiredSubgroupSize = shader->matrix_subgroup_size;
        create.stage.pNext = &subgroup;
        create.stage.flags = VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT;
    }
    if (diagnostics) diagnostics->specialization_cache_hit = false;
    if (shader->native->capture_statistics) {
        auto instrumented = create;
        instrumented.flags |= VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR;
        const auto status = create_compute_pipeline(*shader->native, instrumented, pipeline, diagnostics);
        if (status == VK_SUCCESS) {
            has_statistics = true;
            return;
        }
        if (status == VK_ERROR_DEVICE_LOST) check(status, "create profiling pipeline");
    }
    check(create_compute_pipeline(*shader->native, create, pipeline, diagnostics), "create compute pipeline");
}
std::expected<std::shared_ptr<ShaderModule>, Error>
VulkanDevice::compile_module(const rhi::ComputeCompileRequest &request) {
    const auto &f = request.prepared->function;
    const auto &options = request.options;
    const auto group = f->effective_block_size();
    std::string diagnostic_source;
    try {
        codegen::SpirvOptions codegen_options{.fast_math = options.fast_math,
                                              .immutable_locals = options.spirv_immutable_locals};
        codegen_options.max_push_constant_bytes = native->properties.limits.maxPushConstantsSize;
        codegen_options.disassemble = false;
        if (!f->tile_dots.empty()) {
            auto queried = extension(rhi::ComputeFeaturesExtension::extension_name);
            const auto features =
                queried ? std::dynamic_pointer_cast<rhi::ComputeFeaturesExtension>(*queried) : nullptr;
            if (features) {
                const auto &caps = features->features;
                if (caps.cooperative_matrix.multiply_add.enabled && caps.cooperative_matrix.compute_stage &&
                    caps.cooperative_matrix.vulkan_memory_model.enabled && caps.precision.float16_arithmetic.enabled &&
                    caps.subgroup.size_control.enabled && caps.subgroup.full_subgroups.enabled &&
                    caps.subgroup.default_size) {
                    const auto mode = std::find_if(
                        caps.cooperative_matrix.modes.begin(), caps.cooperative_matrix.modes.end(),
                        [](const auto &mode) {
                            return mode.a == MatrixComponent::float16 && mode.b == MatrixComponent::float16 &&
                                   mode.accumulator == MatrixComponent::float32 &&
                                   mode.result == MatrixComponent::float32 && mode.scope == MatrixScope::subgroup &&
                                   !mode.saturating_accumulation && mode.m && mode.n && mode.k;
                        });
                    if (mode != caps.cooperative_matrix.modes.end()) {
                        codegen_options.native_tile_matmul =
                            codegen::SpirvOptions::TileMatmulMode{mode->m,
                                                                  mode->n,
                                                                  mode->k,
                                                                  caps.subgroup.default_size,
                                                                  group.x,
                                                                  native->properties.limits.maxComputeSharedMemorySize};
                    }
                }
            }
        }
        runes::detail::ArtifactStats stats;
        auto a = codegen::detail::cached_spirv(shader_disk_cache(), *f, request.prepared->preparation_identity,
                                               codegen_options, stats);
        if (auto *d = options.diagnostics) {
            d->codegen_cache_hit = stats.hit;
            d->codegen_cache_lookup_ms = stats.lookup_ms;
            d->spirv_codegen_and_validation_ms = stats.build_ms;
        }
        if (!a) return std::unexpected(a.error());
        if (a->uses_float_atomic_add) {
            auto queried = extension(rhi::ComputeFeaturesExtension::extension_name);
            if (!queried) return std::unexpected(queried.error());
            const auto features = std::dynamic_pointer_cast<rhi::ComputeFeaturesExtension>(*queried);
            if (!features)
                return std::unexpected(
                    error("compute feature extension has an incompatible type", ErrorCode::invalid_program));
            const auto &feature = features->features.atomics.buffer_f32_add;
            if (!feature.known || !feature.supported || !feature.enabled || !feature.lowered)
                return std::unexpected(
                    error("Vulkan buffer FP32 atomic add requires supported optional compute features",
                          ErrorCode::unsupported));
        }
        // Module creation consumes the artifact even if the driver rejects
        // it. Keep the diagnostic text available without copying it.
        diagnostic_source = std::move(a->assembly);
        validate_pipeline_resources(*native, {&*a});
        auto module = create_module(native, std::move(*a));
        module->artifact.assembly = std::move(diagnostic_source);
        if (module->artifact.uses_tile_matmul)
            module->matrix_subgroup_size = codegen_options.native_tile_matmul->subgroup_size;
        return module;
    } catch (const Failure &e) {
        auto diagnostic = e.error;
        if (diagnostic.generated_source.empty()) diagnostic.generated_source = std::move(diagnostic_source);
        return std::unexpected(std::move(diagnostic));
    }
}

std::expected<std::shared_ptr<rhi::PipelineImpl>, Error>
VulkanDevice::compile_impl(const rhi::ComputeCompileRequest &request) {
    const auto &f = request.prepared->function;
    const auto &options = request.options;
    const auto hash = _recent.hash(request.prepared, [&] {
        std::uint64_t value = 14695981039346656037ull;
        auto byte = [&](std::uint8_t v) { value = (value ^ v) * 1099511628211ull; };
        runes::detail::ProgramEncoder{byte}.program(*f, false);
        return value;
    });
    // Local size is a specialization constant. A different shape can reuse
    // the module even after the last wrapper for this shader was released.
    const ShaderKey key{hash, request.prepared->preparation_identity, options.optimize_ir, options.fast_math,
                        options.spirv_immutable_locals};
    const auto group = f->effective_block_size();
    if (options.diagnostics) options.diagnostics->backend_cache_lookup = true;
    bool shader_hit{}, program_hit{};
    const auto build = [&]() -> std::expected<std::shared_ptr<VulkanProgram>, Error> {
        auto module = _modules.get(key, shader_hit, [&] { return compile_module(request); });
        if (!module) return std::unexpected(module.error());
        auto program = std::make_shared<VulkanProgram>();
        program->shader = std::move(*module);
        try {
            VkPipelineLayoutCreateInfo create{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
            create.setLayoutCount = 1;
            create.pSetLayouts = &program->shader->set_layout;
            const VkPushConstantRange values{VK_SHADER_STAGE_COMPUTE_BIT, 0u, program->shader->artifact.value_words * 4u};
            if (program->shader->artifact.uses_push_constants) {
                create.pushConstantRangeCount = 1;
                create.pPushConstantRanges = &values;
            }
            check(native->vk.vkCreatePipelineLayout(native->device, &create, nullptr, &program->layout), "create compute layout");
            program->specialize(group, options.diagnostics);
            return program;
        } catch (const Failure &e) {
            auto diagnostic = e.error;
            if (diagnostic.generated_source.empty()) diagnostic.generated_source = program->shader->artifact.assembly;
            return std::unexpected(std::move(diagnostic));
        }
    };
    const auto wrap = [&](std::shared_ptr<VulkanProgram> program) {
        auto p = std::make_shared<VulkanPipeline>(request);
        p->owner = shared_from_this();
        p->device_id = device_id();
        p->backend = kind();
        p->program = std::move(program);
        p->generated_source = p->program->shader->artifact.assembly;
        p->native_tile_matmul = p->program->shader->artifact.uses_tile_matmul;
        if (p->program->has_statistics) {
            std::scoped_lock lock{profile_mutex};
            std::erase_if(profiled_programs, [](const auto &item) { return item.second.expired(); });
            profiled_programs[p->profile_id] = p->program;
        }
        return p;
    };
    auto pipeline = _recent.get({key, group}, program_hit, build, wrap);
    if (auto *d = options.diagnostics; d && pipeline) {
        const auto &artifact = (*pipeline)->program->shader->artifact;
        d->backend_cache_hit = shader_hit || program_hit;
        d->specialization_cache_hit = program_hit;
        d->local_storage = artifact.local_storage;
        d->artifact_bytes = artifact.words.size() * sizeof(std::uint32_t);
    }
    return pipeline;
}
} // namespace runes::vulkan::detail

namespace runes::vulkan {
std::vector<ExecutableStatistic> executable_statistics(const Device &device) {
    auto impl = std::dynamic_pointer_cast<detail::VulkanDevice>(device.implementation());
    if (!impl || !impl->native->capture_statistics) return {};
    const auto &n = *impl->native;
    if (!n.vk.vkGetPipelineExecutablePropertiesKHR || !n.vk.vkGetPipelineExecutableStatisticsKHR) return {};
    std::map<std::string, std::weak_ptr<detail::VulkanProgram>> programs;
    {
        std::scoped_lock lock{impl->profile_mutex};
        programs = impl->profiled_programs;
    }
    std::vector<ExecutableStatistic> result;
    for (const auto &[id, weak] : programs) {
        auto program = weak.lock();
        if (!program) continue;
        VkPipelineInfoKHR info{VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR};
        info.pipeline = program->pipeline;
        std::uint32_t count{};
        auto properties = n.vk.vkGetPipelineExecutablePropertiesKHR;
        if (properties(n.device, &info, &count, nullptr) != VK_SUCCESS || !count) continue;
        std::vector<VkPipelineExecutablePropertiesKHR> props(count, {VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_PROPERTIES_KHR});
        if (properties(n.device, &info, &count, props.data()) != VK_SUCCESS) continue;
        for (std::uint32_t i = 0; i < count; ++i) {
            VkPipelineExecutableInfoKHR executable{VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR};
            executable.pipeline = program->pipeline;
            executable.executableIndex = i;
            auto statistics = n.vk.vkGetPipelineExecutableStatisticsKHR;
            std::uint32_t size{};
            if (statistics(n.device, &executable, &size, nullptr) != VK_SUCCESS || !size) continue;
            std::vector<VkPipelineExecutableStatisticKHR> rows(size, {VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_STATISTIC_KHR});
            if (statistics(n.device, &executable, &size, rows.data()) != VK_SUCCESS) continue;
            for (std::uint32_t j = 0; j < size; ++j) {
                const auto &row = rows[j];
                ExecutableStatistic value{id, props[i].name, row.name, row.description, {}};
                switch (row.format) {
                case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_BOOL32_KHR: value.value = row.value.b32 != 0; break;
                case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_INT64_KHR: value.value = row.value.i64; break;
                case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR: value.value = row.value.u64; break;
                case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_FLOAT64_KHR: value.value = row.value.f64; break;
                default: continue;
                }
                result.push_back(std::move(value));
            }
        }
    }
    return result;
}
} // namespace runes::vulkan
