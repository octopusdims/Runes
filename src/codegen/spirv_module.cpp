#include "spirv_generator.hpp"
#include "dispatch_values.hpp"
#include "texture_usage.hpp"
#include "ir/uniformity.hpp"
#include <algorithm>
#include <bit>
#include <iomanip>
#include <stdexcept>

namespace runes::codegen::detail {

void SpirvGenerator::classify_locals() {
    const auto count = f.nodes.size();
    immutable_locals.resize(count);
    immutable_values.resize(count);
    float_atomic_buffers.resize(f.parameters.size());
    std::vector<bool> written(count), initialized(count);
    // The IR arena is shared, but Function storage belongs to a single SPIR-V
    // function. Track the owner at each definition, including effect-result
    // storage. Calls never transfer their caller's locals to another frame.
    std::vector<bool> reachable(f.blocks.size());
    std::vector<std::size_t> owner(count);
    frame_locals.resize(f.module.functions.size() + 1);
    for (std::size_t frame = 0; frame < frame_locals.size(); ++frame) {
        auto entry = f.entry_block;
        if (frame) {
            const auto &fn = f.module.functions[frame - 1];
            entry = fn.entry_block;
            for (std::size_t i = 0; i < fn.parameters.size(); ++i) {
                const auto formal = fn.parameters[i];
                owner.at(formal) = frame;
                initialized.at(formal) = i < fn.value_count + fn.reference_count;
            }
        }
        std::vector pending{entry};
        while (!pending.empty()) {
            const auto block = pending.back();
            pending.pop_back();
            if (reachable.at(block)) continue;
            reachable[block] = true;
            for (const auto &s : f.block(block).statements) {
                using K = ir::StatementKind;
                if (s.body != ir::invalid_block) pending.push_back(s.body);
                if (s.else_body != ir::invalid_block) pending.push_back(s.else_body);
                if (s.kind == K::declare_local || s.kind == K::for_ || s.kind == K::expression)
                    owner.at(s.operands[0]) = frame;
                if (s.kind == K::declare_local) {
                    initialized[s.operands[0]] = s.operands[1] != ir::invalid_node;
                } else if (s.kind == K::assign_local || s.kind == K::for_) {
                    // for_ writes its induction local without assign_local statements.
                    written[s.operands[0]] = true;
                } else if (s.kind == K::call) {
                    const auto &site = f.module.calls.at(s.index);
                    const auto &fn = f.module.functions.at(site.function);
                    for (std::size_t i = fn.value_count; i < site.arguments.size(); ++i)
                        written.at(site.arguments[i]) = true;
                }
            }
        }
    }
    auto &metrics = artifact.local_storage;
    metrics.supported = true;
    metrics.enabled = options.immutable_locals;
    // Compute entries are split into separate selection(active) regions at
    // top-level barriers. Lexical IR scope alone does not prove dominance
    // between these generated regions; retain storage for the whole entry.
    metrics.control_flow_fallback =
        f.entry == runes::EntryKind::compute &&
        std::any_of(f.block(f.entry_block).statements.begin(), f.block(f.entry_block).statements.end(),
                    [](const auto &s) { return s.kind == ir::StatementKind::barrier; });

    // Atomic and trace nodes retain their own result storage. A local
    // snapshot reads that storage at its declaration, just like any other
    // initializer; its dependencies do not affect write-once eligibility.
    for (const auto &n : f.nodes) {
        if (n.kind == ir::NodeKind::atomic_fetch_add && n.type == f32) {
            float_atomic_buffers.at(n.index) = true;
            artifact.uses_float_atomic_add = true;
        }
        if (ir::is_collective(n.kind) || n.kind == ir::NodeKind::atomic_fetch_add ||
            n.kind == ir::NodeKind::trace_closest || n.kind == ir::NodeKind::trace_occluded)
            frame_locals[owner[n.id]].push_back(n.id);
        if (n.kind != ir::NodeKind::local) continue;
        if (written[n.id]) ++metrics.mutable_locals;
        const bool eligible = initialized[n.id] && !written[n.id];
        if (eligible) ++metrics.eligible;
        immutable_locals[n.id] = eligible && metrics.enabled && !metrics.control_flow_fallback;
        if (immutable_locals[n.id])
            ++metrics.lowered;
        else {
            ++metrics.retained;
            frame_locals[owner[n.id]].push_back(n.id);
        }
    }
}

void SpirvGenerator::emit_locals(std::size_t frame) {
    for (const auto local : frame_locals[frame]) {
        const auto p = pointer(type(f.node(local).type), "Function");
        locals[local] = id();
        body << locals[local] << " = OpVariable " << p << " Function\n";
        ++artifact.local_storage.function_variables;
    }
    if (!uses_ray_query) return;
    for (const auto local : frame_locals[frame]) {
        const auto &n = f.node(local);
        if (n.kind == ir::NodeKind::trace_closest || n.kind == ir::NodeKind::trace_occluded) {
            const auto p = pointer("%ray_query_type", "Function");
            const auto query = id();
            body << query << " = OpVariable " << p << " Function\n";
            ++artifact.local_storage.function_variables;
            ray_queries[n.id] = query;
            if (n.kind == ir::NodeKind::trace_closest) {
                constexpr std::array<T, 4> field_types{f32, u32, u32, T{S::f32, 2}};
                auto &fields = ray_results[n.id];
                for (std::size_t i = 0; i < fields.size(); ++i) {
                    const auto field_pointer = pointer(type(field_types[i]), "Function");
                    fields[i] = id();
                    body << fields[i] << " = OpVariable " << field_pointer << " Function\n";
                    ++artifact.local_storage.function_variables;
                }
            }
        }
    }
}

void SpirvGenerator::emit_helpers() {
    if (f.module.functions.empty()) return;
    helper_types.emplace("OpTypeFunction " + type({}), "%fn_type");

    // Intern signatures and reserve all function IDs before emitting any
    // bodies. A helper may call a function defined later in the arena.
    helpers.reserve(f.module.functions.size());
    for (const auto &fn : f.module.functions) {
        const auto parameter_type = [&](std::size_t i) { return type(f.node(fn.parameters[i]).type); };
        const auto outputs = fn.parameters.size() - fn.value_count;
        auto result_type = type({});
        if (outputs == 1) {
            result_type = parameter_type(fn.value_count);
        } else if (outputs > 1) {
            std::string members{"OpTypeStruct"};
            for (std::size_t i = fn.value_count; i < fn.parameters.size(); ++i) members += ' ' + parameter_type(i);
            result_type = helper_type(members);
        }
        auto signature = "OpTypeFunction " + result_type;
        for (std::size_t i = 0; i < fn.value_count + fn.reference_count; ++i) signature += ' ' + parameter_type(i);
        helpers.push_back({id(), result_type, helper_type(signature)});
    }

    for (std::size_t i = 0; i < helpers.size(); ++i) {
        current_helper = i;
        const auto &fn = f.module.functions[i];
        const auto &helper = helpers[i];
        body << helper.name << " = OpFunction " << helper.return_type << " DontInline " << helper.signature << '\n';
        std::vector<std::string> inputs;
        for (std::size_t k = 0; k < fn.value_count + fn.reference_count; ++k)
            inputs.push_back(result("OpFunctionParameter", type(f.node(fn.parameters[k]).type)));
        label(id());
        emit_locals(i + 1);
        for (std::size_t k = 0; k < fn.parameters.size(); ++k) {
            const auto formal = fn.parameters[k];
            if (immutable_locals[formal])
                immutable_values[formal] = inputs.at(k);
            else
                store(locals[formal], k < inputs.size() ? inputs[k] : zero(type(f.node(formal).type)));
        }
        block(fn.entry_block);
        if (!terminated) emit_return();
        body << "OpFunctionEnd\n";
    }
    current_helper.reset();
}

SpirvGenerator::SpirvGenerator(const ir::Function &function, const SpirvOptions &o) : f{function}, options{o} {
    classify_locals();
    if (o.native_tile_matmul) {
        const auto &mode = *o.native_tile_matmul;
        matrices = detail::tile_matrix_storage(function, mode.m, mode.n, mode.k, mode.subgroup_size,
                                               mode.threadgroup_size, mode.max_shared_bytes);
    } else
        matrices.layouts.resize(function.tile_dots.size());
    artifact.uses_tile_matmul = matrices.used();
}

SpirvArtifact SpirvGenerator::generate() {
    artifact.entry = f.entry;
    uses_ray_query = std::any_of(f.parameters.begin(), f.parameters.end(), [](const auto &parameter) {
        return parameter.kind == runes::ParameterKind::acceleration_structure;
    });
    if (uses_ray_query) {
        declarations << "%accel_type = OpTypeAccelerationStructureKHR\n%ray_query_type = OpTypeRayQueryKHR\n";
    }
    auto uint_type = type(u32), float_type = type(f32), void_type = type({});
    declarations << "%fn_type = OpTypeFunction " << void_type << "\n%word_array = OpTypeRuntimeArray " << uint_type
                 << "\n%words_block = OpTypeStruct %word_array\n"
                 << "%texture_sampled = OpTypeImage " << float_type << " 2D 0 0 0 1 Unknown\n"
                 << "%texture_storage = OpTypeImage " << float_type << " 2D 0 0 0 2 Rgba32f\n"
                 << "%sampled_image = OpTypeSampledImage %texture_sampled\n%sampler_type = OpTypeSampler\n";
    annotations << "OpDecorate %word_array ArrayStride 4\nOpMemberDecorate %words_block 0 Offset "
                   "0\nOpDecorate %words_block Block\n";
    if (artifact.uses_float_atomic_add) {
        declarations << "%float_array = OpTypeRuntimeArray " << float_type
                     << "\n%floats_block = OpTypeStruct %float_array\n";
        annotations << "OpDecorate %float_array ArrayStride 4\n"
                       "OpMemberDecorate %floats_block 0 Offset 0\n"
                       "OpDecorate %floats_block Block\n";
    }
    artifact.descriptor_set = f.entry == runes::EntryKind::fragment ? 1 : 0;
    auto value_words = dispatch_value_words(f);
    if (!value_words) throw std::runtime_error{value_words.error().message};
    artifact.value_words = *value_words;
    artifact.uses_push_constants = *value_words != 0 && *value_words <= options.max_push_constant_bytes / 4;
    if (artifact.uses_push_constants) {
        const auto length = constant(*value_words);
        declarations << "%push_words = OpTypeArray " << uint_type << ' ' << length
                     << "\n%push_block = OpTypeStruct %push_words\n";
        annotations << "OpDecorate %push_words ArrayStride 4\n"
                       "OpMemberDecorate %push_block 0 Offset 0\n"
                       "OpDecorate %push_block Block\n";
        global("%push_block", "PushConstant", "%push");
    }
    const bool writable_buffers = std::any_of(f.parameters.begin(), f.parameters.end(), [](const auto &p) {
        return p.kind == runes::ParameterKind::buffer && p.access != runes::ResourceAccess::read;
    });
    const bool writable_textures = std::any_of(f.parameters.begin(), f.parameters.end(), [](const auto &p) {
        return p.kind == runes::ParameterKind::texture && p.access != runes::ResourceAccess::read;
    });
    const auto textures = detail::texture_usage(f);
    std::uint32_t value_offset{};
    for (unsigned k = 0; k < f.parameters.size(); ++k) {
        auto &p = f.parameters[k];
        if (p.kind == ParameterKind::value) {
            const auto words = static_cast<std::uint32_t>(p.element_type.storage_scalar_count());
            artifact.parameters.push_back({value_offset, SpirvResourceKind::value, p.element_type, p.access,
                                           words * 4u, p.element_type.column_stride() * 4u});
            value_offset += words;
            args.emplace_back(artifact.uses_push_constants ? "%push" : "%metadata");
            image_types.emplace_back();
            continue;
        }
        auto kind = SpirvResourceKind::storage_buffer;
        if (p.kind == runes::ParameterKind::sampler) kind = SpirvResourceKind::sampler;
        if (p.kind == runes::ParameterKind::acceleration_structure) kind = SpirvResourceKind::acceleration_structure;
        if (p.kind == runes::ParameterKind::texture) {
            if (textures[k].conflicts(p.access))
                throw std::runtime_error{"a sampled texture cannot also use direct read/write access"};
            kind = textures[k].sampled ? SpirvResourceKind::sampled_image : SpirvResourceKind::storage_image;
        }
        auto n = "%arg" + std::to_string(k);
        resource(n, kind, k, float_atomic_buffers[k]);
        // Runtime bindings may use the same allocation for different parameters.
        // GLSL450 otherwise permits the consumer to assume distinct storage.
        if (p.kind == runes::ParameterKind::buffer || p.kind == runes::ParameterKind::texture)
            annotations << "OpDecorate " << n << " Aliased\n";
        args.push_back(n);
        image_types.push_back(kind == SpirvResourceKind::sampled_image ? "%texture_sampled" : "%texture_storage");
        const auto scalar_bytes = p.element_type.is_void() ? 0u : p.element_type.is_bool() ? 1u : 4u;
        artifact.parameters.push_back({k, kind, p.element_type, p.access,
                                       p.element_type.storage_scalar_count() * scalar_bytes,
                                       p.element_type.column_stride() * scalar_bytes, p.element_type.is_bool(), p.texture_count});
        // NonWritable describes the backing memory for the whole module,
        // not just stores through this parameter. A write via an alias
        // invalidates it. Uniforms and metadata have separate allocations.
        const bool readonly_memory = p.kind == runes::ParameterKind::uniform ||
                                     (p.access == runes::ResourceAccess::read &&
                                      ((p.kind == runes::ParameterKind::buffer && !writable_buffers) ||
                                       (p.kind == runes::ParameterKind::texture && !writable_textures)));
        if ((kind == SpirvResourceKind::storage_buffer || kind == SpirvResourceKind::storage_image) && readonly_memory)
            annotations << "OpDecorate " << n << " NonWritable\n";
    }
    artifact.metadata_binding = static_cast<std::uint32_t>(f.parameters.size());
    resource("%metadata", SpirvResourceKind::storage_buffer, artifact.metadata_binding);
    annotations << "OpDecorate %metadata NonWritable\n";
    if (f.entry == runes::EntryKind::compute) {
        global_id = builtin({S::u32, 3}, "GlobalInvocationId");
        local_id = builtin({S::u32, 3}, "LocalInvocationId");
        group_id = builtin({S::u32, 3}, "WorkgroupId");
        for (const auto &node : f.nodes) {
            if (node.kind == ir::NodeKind::subgroup_size && subgroup_size_id.empty())
                subgroup_size_id = builtin(u32, "SubgroupSize");
            if (node.kind == ir::NodeKind::subgroup_lane_id && subgroup_lane_id.empty())
                subgroup_lane_id = builtin(u32, "SubgroupLocalInvocationId");
        }
        for (int k = 0; k < 3; ++k) {
            declarations << "%local" << k << " = OpSpecConstant " << uint_type << " 1\n";
            annotations << "OpDecorate %local" << k << " SpecId " << k << '\n';
        }
    } else {
        if (f.entry == runes::EntryKind::vertex) {
            vertex_id = builtin(i32, "VertexIndex");
            instance_id = builtin(i32, "InstanceIndex");
            position = global(type({S::f32, 4}), "Output");
            annotations << "OpDecorate " << position << " BuiltIn Position\n";
            artifact.vertices_binding = artifact.metadata_binding + 1;
            resource("%vertices", SpirvResourceKind::storage_buffer, *artifact.vertices_binding);
            annotations << "OpDecorate %vertices NonWritable\n";
        } else {
            color = global(type({S::f32, 4}), "Output");
            annotations << "OpDecorate " << color << " Location 0\n";
        }
        for (auto &v : options.varyings) {
            auto n = global(type(io_type(v.type)), f.entry == runes::EntryKind::vertex ? "Output" : "Input");
            varyings[v.logical_location] = n;
            annotations << "OpDecorate " << n << " Location " << v.location << '\n';
            if (v.type.scalar != S::f32) annotations << "OpDecorate " << n << " Flat\n";
        }
    }
    for (auto &a : f.shared_allocations)
        shared_arrays.push_back(global(array_type(a.element_type, a.count), "Workgroup"));
    if (matrices.used()) {
        const auto &mode = *options.native_tile_matmul;
        half_type = id();
        declarations << half_type << " = OpTypeFloat 16\n";
        const auto scope = constant(3), m = constant(mode.m), n = constant(mode.n), k = constant(mode.k);
        const auto a_use = constant(0), b_use = constant(1), c_use = constant(2);
        matrix_a_type = id();
        matrix_b_type = id();
        matrix_c_type = id();
        declarations << matrix_a_type << " = OpTypeCooperativeMatrixKHR " << half_type << ' ' << scope << ' ' << m
                     << ' ' << k << ' ' << a_use << '\n';
        declarations << matrix_b_type << " = OpTypeCooperativeMatrixKHR " << half_type << ' ' << scope << ' ' << k
                     << ' ' << n << ' ' << b_use << '\n';
        declarations << matrix_c_type << " = OpTypeCooperativeMatrixKHR " << float_type << ' ' << scope << ' ' << m
                     << ' ' << n << ' ' << c_use << '\n';
        matrix_zero = id();
        const auto float_zero = zero(float_type);
        declarations << matrix_zero << " = OpConstantComposite " << matrix_c_type << ' ' << float_zero << '\n';
        matrix_a = global(array_type(half_type, matrices.a), "Workgroup");
        matrix_b = global(array_type(half_type, matrices.b), "Workgroup");
        matrix_output = global(array_type(f32, matrices.output), "Workgroup");
        subgroup_id = builtin(u32, "SubgroupId");
    }
    if (uses_ray_query) emit_curve_function();
    locals.resize(f.nodes.size());
    emit_helpers();
    body << "%main = OpFunction " << void_type << " None %fn_type\n";
    label(id());
    emit_locals(0);
    for (auto &a : f.private_allocations) {
        auto t = array_type(a.element_type, a.count), p = pointer(t, "Function"), n = id();
        body << n << " = OpVariable " << p << " Function " << zero(t) << '\n';
        ++artifact.local_storage.function_variables;
        private_arrays.push_back(n);
    }
    if (!position.empty()) store(position, zero(type({S::f32, 4})));
    if (!color.empty()) store(color, zero(type({S::f32, 4})));
    if (f.entry == runes::EntryKind::vertex)
        for (auto &v : options.varyings) store(varyings.at(v.logical_location), zero(type(io_type(v.type))));
    if (f.entry == runes::EntryKind::compute && ir::detail::requires_full_threadgroups(f)) {
        // Runtime enforces full groups for this execution model. Wrapping
        // nested barriers in a lane-dependent active selection would
        // invalidate uniform control flow, even when every lane is active.
        block(f.entry_block);
    } else if (f.entry == runes::EntryKind::compute) {
        auto gid = load({S::u32, 3}, global_id);
        active = constant(1, boolean);
        for (unsigned k = 0; k < 3; ++k) {
            auto valid = value("OpULessThan", boolean, extract(u32, gid, k) + ' ' + word("%metadata", constant(k)));
            active = value("OpLogicalAnd", boolean, active + ' ' + valid);
        }
        const auto &statements = f.block(f.entry_block).statements;
        std::size_t start = 0;
        for (std::size_t k = 0; k <= statements.size(); ++k) {
            if (k != statements.size() && statements[k].kind != ir::StatementKind::barrier) continue;
            if (start != k)
                selection(active, [&] {
                    for (auto j = start; j < k && !terminated; ++j) statement(statements[j]);
                });
            if (k != statements.size()) statement(statements[k]);
            start = k + 1;
        }
    } else
        block(f.entry_block);
    if (!terminated) body << "OpReturn\n";
    body << "OpFunctionEnd\n";
    std::ostringstream module;
    module << "OpCapability Shader\nOpCapability ImageQuery\n";
    if (std::any_of(f.parameters.begin(), f.parameters.end(), [](const auto &p) { return p.texture_count != 0; }))
        module << "OpCapability ShaderNonUniform\nOpCapability SampledImageArrayNonUniformIndexing\n";
    artifact.uses_strict_float32 =
        !options.fast_math &&
        std::any_of(f.nodes.begin(), f.nodes.end(), [](const auto &node) { return node.type.scalar == S::f32; });
    if (artifact.uses_strict_float32) module << "OpCapability SignedZeroInfNanPreserve\n";
    if (ir::has_subgroup_nodes(f) || matrices.used()) module << "OpCapability GroupNonUniform\n";
    if (matrices.used())
        module << "OpCapability Float16\nOpCapability VulkanMemoryModel\n"
                  "OpCapability CooperativeMatrixKHR\nOpExtension \"SPV_KHR_cooperative_matrix\"\n";
    if (ir::has_collectives(f)) module << "OpCapability GroupNonUniformArithmetic\n";
    if (artifact.uses_float_atomic_add) module << "OpCapability AtomicFloat32AddEXT\n";
    if (uses_ray_query) {
        module << "OpCapability RayQueryKHR\nOpCapability PhysicalStorageBufferAddresses\n"
                  "OpExtension \"SPV_KHR_ray_query\"\nOpExtension \"SPV_KHR_physical_storage_buffer\"\n";
    }
    if (artifact.uses_float_atomic_add) module << "OpExtension \"SPV_EXT_shader_atomic_float_add\"\n";
    if (artifact.uses_strict_float32) module << "OpExtension \"SPV_KHR_float_controls\"\n";
    if (uses_math) {
        module << "%glsl = OpExtInstImport \"GLSL.std.450\"\n";
    }
    module << "OpMemoryModel " << (uses_ray_query ? "PhysicalStorageBuffer64 " : "Logical ")
           << (matrices.used() ? "Vulkan\n" : "GLSL450\n")
           << "OpEntryPoint "
           << (f.entry == runes::EntryKind::compute  ? "GLCompute"
               : f.entry == runes::EntryKind::vertex ? "Vertex"
                                                     : "Fragment")
           << " %main \"main\"";
    for (auto &v : interfaces) module << ' ' << v;
    module << '\n';
    if (f.entry == runes::EntryKind::compute) module << "OpExecutionModeId %main LocalSizeId %local0 %local1 %local2\n";
    if (f.entry == runes::EntryKind::fragment) module << "OpExecutionMode %main OriginUpperLeft\n";
    if (artifact.uses_strict_float32) module << "OpExecutionMode %main SignedZeroInfNanPreserve 32\n";
    module << annotations.view() << declarations.view() << body.view();
    artifact.assembly = std::move(module).str();
    return std::move(artifact);
}

} // namespace runes::codegen::detail
