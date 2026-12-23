#include "compiler.hpp"
#include "compiler/entry_cache.hpp"
#include "preparation_cache.hpp"
#include "ast/function_publication.hpp"
#include "core/reachable_blocks.hpp"
#include <runes/runtime/kernel.hpp>
#include <runes/runtime/capture.hpp>
#include <runes/runtime/diagnostics.hpp>
#include <runes/runtime/profiling.hpp>
#include <runes/runtime/rhi/compute_features.hpp>
#include <algorithm>
#include <chrono>

namespace runes::detail {
std::expected<rhi::ComputeCompileRequest, Error> prepare_entry(
    rhi::DeviceImpl &device, compiler::EntrySource source, const ir::EntryLayout *layout,
    std::span<const CaptureBinding> captures, std::size_t explicit_count, CompileOptions options,
    dsl::RecordingDiagnostics recording) {
    if (options.diagnostics) *options.diagnostics = {};
    auto description = compiler::describe_entry(source, layout);
    if (!description) return std::unexpected(description.error());
    const auto &signature = description->signature;
    if (auto valid = validate_captures(captures, signature.parameters, explicit_count, device.device_id()); !valid)
        return std::unexpected(valid.error());
    const auto group = std::visit([](const auto &entry) { return entry->effective_block_size(); }, source);
    if (signature.entry == EntryKind::compute) {
        const auto limits = device.capabilities();
        for (const auto &parameter : signature.parameters) {
            if (parameter.texture_count &&
                (!limits.texture_tables.enabled || parameter.texture_count > limits.texture_tables.max_count))
                return std::unexpected(Error{.code = ErrorCode::unsupported,
                                             .message = "texture table exceeds device capabilities"});
        }
        if (!valid_block_size(group, signature.dimensions) || group.x > limits.max_threadgroup_size_x ||
            group.y > limits.max_threadgroup_size_y || group.z > limits.max_threadgroup_size_z ||
            static_cast<std::uint64_t>(group.x) * group.y > limits.max_threads_per_threadgroup / group.z)
            return std::unexpected(Error{.code = ErrorCode::invalid_binding,
                .message = "kernel block size is incompatible with its dimensions or device limits"});
    }
    std::vector<ir::ImmutableBufferFacts> facts;
    std::vector<rhi::ImmutableSpecializationBinding> requirements;
    std::size_t remaining = options.immutable_fact_bytes, skipped{};
    for (const auto &capture : captures) {
        if (capture.descriptor.kind != ParameterKind::buffer) continue;
        const auto buffer = std::dynamic_pointer_cast<rhi::BufferState>(capture.resource);
        if (!buffer || !buffer->is_immutable() || !buffer->has_immutable_contents()) continue;
        const auto words = buffer->immutable_words();
        if (!options.immutable_fact_bytes || words.size_bytes() > remaining) { ++skipped; continue; }
        facts.push_back({capture.parameter_index, buffer->type, buffer->count, {words.begin(), words.end()}});
        if (options.optimize_ir)
            requirements.push_back({capture.parameter_index, buffer->type, buffer->count, buffer->element_size,
                                    {words.begin(), words.end()}});
        remaining -= words.size_bytes();
    }
    const ir::OptimizationOptions optimization{
        .enabled = options.optimize_ir,
        .eliminate_dead_private_writes = options.eliminate_dead_private_writes,
        .reuse_region_expressions = options.reuse_region_expressions,
        .immutable_buffers = facts,
        .immutable_fact_bytes = options.immutable_fact_bytes,
        .max_specializations_per_region = options.max_specializations_per_region,
        .max_added_nodes = options.max_added_nodes,
        .max_added_statements = options.max_added_statements,
        .max_growth_percent = options.max_growth_percent};
    const auto kind = device.kind();
    const bool functions = kind == rhi::BackendKind::interpreter || kind == rhi::BackendKind::vulkan ||
                           kind == rhi::BackendKind::cpu || kind == rhi::BackendKind::metal;
    // No target has qualified the scalar trial as an execution-speed default.
    // Trials stay per compile, never process-wide or implicit on another device.
    const auto auto_profile = options.experimental_auto_preserve && !options.fast_math && options.optimize_ir
        ? ir::AutoCallProfile::scalar_arithmetic : ir::AutoCallProfile::inline_only;
    ArtifactStats stats;
    auto prepared = compiler::prepare_cached_entry(
        {std::move(source), layout, optimization, options.call_policy, functions, true, auto_profile},
        device.shader_disk_cache(), stats);
    if (auto *d = options.diagnostics) {
        d->optimized_ir_cache_hit = stats.hit;
        d->optimized_ir_cache_lookup_ms = stats.lookup_ms;
    }
    if (!prepared) return std::unexpected(prepared.error());
    prepared->diagnostics.optimizations.budget_fallbacks += skipped;
    if (skipped) prepared->diagnostics.optimizations.fallbacks.push_back(
        {"immutable capture exceeds remaining fact budget", skipped});
    for (const auto &dot : prepared->function->tile_dots)
        if (group.x != dot.group_size || group.y != 1 || group.z != 1)
            return std::unexpected(Error{.code = ErrorCode::invalid_binding,
                .message = "tile dot compilation requires its recorded one-dimensional threadgroup size"});
    if (options.diagnostics) {
        auto &d = options.diagnostics->preparation;
        if (prepared->translation) d.merge(*prepared->translation);
        d.merge(prepared->diagnostics);
        d.recording_ms = recording.recording_ms;
        d.recording_regions = std::move(recording.regions);
        d.record_validation_ms += recording.validation_ms;
    }
    const auto &required = prepared->requirements;
    if (required.subgroup_size || required.subgroup_lane_id || required.subgroup_sum ||
        (required.float_atomic_add && (device.kind() == rhi::BackendKind::vulkan || device.kind() == rhi::BackendKind::metal))) {
        auto queried = device.extension(rhi::ComputeFeaturesExtension::extension_name);
        if (!queried) return std::unexpected(queried.error());
        const auto features = std::dynamic_pointer_cast<rhi::ComputeFeaturesExtension>(*queried);
        if (!features) return std::unexpected(Error{.code = ErrorCode::invalid_program,
            .message = "compute feature extension has an incompatible type"});
        for (const auto &node : prepared->function->nodes) {
            const auto &sg = features->features.subgroup;
            const ComputeFeature *feature = nullptr;
            if (node.kind == ir::NodeKind::subgroup_size) feature = &sg.size_query;
            if (node.kind == ir::NodeKind::subgroup_lane_id) feature = &sg.lane_id_query;
            if (node.kind == ir::NodeKind::subgroup_sum) feature = &sg.sum_f32;
            if (node.kind == ir::NodeKind::atomic_fetch_add && node.type == type_of<float>())
                feature = &features->features.atomics.buffer_f32_add;
            if (feature && (!feature->known || !feature->supported || !feature->enabled || !feature->lowered))
                return std::unexpected(Error{.code = ErrorCode::unsupported,
                    .message = "requested native compute operation is unavailable on this backend",
                    .location = node.location, .node_id = node.id});
        }
    }
    if (required.ray_tracing && !device.capabilities().ray_tracing) {
        for (const auto &node : prepared->function->nodes)
            if (node.kind == ir::NodeKind::trace_closest || node.kind == ir::NodeKind::trace_occluded)
                return std::unexpected(Error{.code = ErrorCode::unsupported,
                    .message = "device does not support ray tracing", .location = node.location, .node_id = node.id});
        return std::unexpected(Error{.code = ErrorCode::unsupported, .message = "device does not support ray tracing"});
    }
    return rhi::ComputeCompileRequest{
        .prepared = std::make_shared<const compiler::PreparedEntry>(std::move(*prepared)),
        .options = options, .captures = captures,
        .immutable_bindings = requirements.empty() ? nullptr
            : std::make_shared<const std::vector<rhi::ImmutableSpecializationBinding>>(std::move(requirements))};
}
} // namespace runes::detail

namespace runes::rhi {
namespace {
std::vector<ResourceAccess> compute_accesses(const ir::Function &function) {
    // Helpers share the entry node and block arenas. Narrow broad read/write
    // permissions once per pipeline, keeping atomics as read-modify-write.
    std::vector<ResourceAccess> result;
    result.reserve(function.parameters.size());
    for (const auto &parameter : function.parameters) result.push_back(parameter.access);
    if (std::ranges::find(result, ResourceAccess::read_write) == result.end()) return result;
    std::vector<unsigned> effects(function.parameters.size());
    for (const auto &n : function.nodes) {
        switch (n.kind) {
        case ir::NodeKind::buffer_read:
        case ir::NodeKind::texture_read:
        case ir::NodeKind::texture_sample_level: effects.at(n.index) |= 1u; break;
        case ir::NodeKind::atomic_fetch_add: effects.at(n.index) |= 3u; break;
        default: break;
        }
    }
    // Unreferenced blocks can survive with optimization disabled. Their
    // statements have no validated parameter indices or runtime effects.
    const auto reachable = runes::detail::structurally_reachable_blocks(function);
    for (const auto &block : function.blocks) {
        if (!reachable[block.id]) continue;
        for (const auto &s : block.statements)
            if (s.kind == ir::StatementKind::buffer_write || s.kind == ir::StatementKind::texture_write)
                effects.at(s.index) |= 2u;
    }
    for (std::size_t i = 0; i < effects.size(); ++i) {
        if (result[i] != ResourceAccess::read_write) continue;
        if (effects[i] == 1u) result[i] = ResourceAccess::read;
        if (effects[i] == 2u) result[i] = ResourceAccess::write;
    }
    return result;
}
} // namespace

PipelineImpl::PipelineImpl(const ComputeCompileRequest &request)
    : prepared{request.prepared}, function{prepared->function},
      parameter_access{compute_accesses(*function)}, block_size{function->effective_block_size()},
      requires_full_threadgroups{prepared->requirements.full_threadgroups}, immutable_bindings{request.immutable_bindings} {
    if (kernel_profiling_enabled()) {
        profile_id = function->name + "-" + std::to_string(ir::stable_hash(*function)) +
                     "-" + std::to_string(prepared->preparation_identity) +
                     (request.options.fast_math ? "-fast-" : "-precise-") +
                     std::to_string(block_size.x) + "x" + std::to_string(block_size.y) + "x" +
                     std::to_string(block_size.z);
    }
}
std::expected<std::shared_ptr<PipelineImpl>, Error> DeviceImpl::compile(
    std::shared_ptr<const ir::Function> function, CompileOptions options, std::span<const CaptureBinding> captures) {
    if (options.diagnostics) *options.diagnostics = {};
    if (!function || function->entry != EntryKind::compute)
        return std::unexpected(Error{.code = ErrorCode::invalid_program, .message = "compute compilation requires a compute entry"});
    if (captures.size() > function->parameters.size())
        return std::unexpected(Error{.code = ErrorCode::invalid_binding, .message = "too many captures"});
    auto request = runes::detail::prepare_entry(*this, function, nullptr, captures,
        function->parameters.size() - captures.size(), options);
    if (!request) return std::unexpected(request.error());
    return lower(*request);
}

std::expected<DeviceImpl::BoundPipeline, Error>
DeviceImpl::compile_recording(const dsl::Function &recording, CompileOptions options) {
    auto bindings = runes::detail::resolve_bindings(recording);
    if (!bindings) return std::unexpected(bindings.error());
    if (recording.ast->entry != EntryKind::compute)
        return std::unexpected(Error{.code = ErrorCode::invalid_program, .message = "Kernel requires a compute entry"});
    const auto count = recording.ast->parameters.size() - recording.ast->captures.size();
    auto result = compile_resolved(recording, bindings->layout ? &*bindings->layout : nullptr,
                                   bindings->captures, count, options);
    if (!result) return std::unexpected(result.error());
    return BoundPipeline{std::move(*result), std::move(bindings->captures)};
}

std::expected<std::shared_ptr<PipelineImpl>, Error> DeviceImpl::compile(const Kernel &kernel, CompileOptions options) {
    if (!kernel.recording().ast) return compile(kernel.ir_ptr(), options, kernel.captures());
    return compile_resolved(kernel.recording(), &kernel.entry_layout(), kernel.captures(), kernel.parameter_count(), options);
}

std::expected<std::shared_ptr<PipelineImpl>, Error> DeviceImpl::compile_resolved(
    const dsl::Function &recording, const ir::EntryLayout *layout, std::span<const CaptureBinding> captures,
    std::size_t explicit_count, CompileOptions options) {
    if (options.diagnostics) *options.diagnostics = {};
    const auto prepare = [&]() -> std::expected<Preparation, Error> {
        auto result = runes::detail::prepare_entry(*this, recording.ast, layout, captures, explicit_count,
                                                    options, recording.diagnostics);
        if (!result) return std::unexpected(result.error());
        return Preparation{std::move(result->prepared), std::move(result->immutable_bindings)};
    };
    // A shared_ptr<const T> alone does not rule out writable handles. Only
    // the recorder can certify that the entire graph has been sealed.
    const bool cacheable = ast::detail::FunctionPublication::immutable(*recording.ast);
    auto key = options;
    key.diagnostics = nullptr;
    const auto indices = layout && !captures.empty() ? std::span{layout->parameter_indices}
                                                      : std::span<const std::uint32_t>{};
    const PreparationLookup lookup{recording.ast, indices, captures, key};
    bool hit = false;
    auto entry = cacheable ? _preparations->get(lookup, hit, prepare) : prepare();
    if (!entry) return std::unexpected(entry.error());
    if (hit) {
        if (auto valid = runes::detail::validate_captures(captures, entry->prepared->signature.parameters,
                                                          explicit_count, device_id()); !valid)
            return std::unexpected(valid.error());
        if (options.diagnostics) options.diagnostics->preparation_cache_hit = true;
    }
    return lower({std::move(entry->prepared), options, captures, std::move(entry->immutable_bindings)});
}

std::expected<std::shared_ptr<PipelineImpl>, Error> DeviceImpl::lower(const ComputeCompileRequest &request) {
    if (!request.options.diagnostics) return compile_impl(request);
    const auto begin = std::chrono::steady_clock::now();
    auto result = compile_impl(request);
    if (result) request.options.diagnostics->kernel_id = (*result)->profile_id;
    request.options.diagnostics->backend_lowering_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count();
    return result;
}
} // namespace runes::rhi
