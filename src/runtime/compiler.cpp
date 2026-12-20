#include "compiler.hpp"
#include "core/reachable_blocks.hpp"
#include <runes/runtime/kernel.hpp>
#include <runes/runtime/capture.hpp>
#include <runes/runtime/diagnostics.hpp>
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
    // The shared-body heuristic reduced preparation times but regressed
    // execution in the scalar/record policy trials on Interpreter, Vulkan
    // and LLVM. Metal still needs native measurements. Keep Auto on the
    // inline baseline until a backend qualifies. Preserve remains explicit.
    constexpr bool auto_preserve = false;
    auto prepared = compiler::prepare_entry(
        {std::move(source), layout, optimization, options.call_policy, functions, auto_preserve});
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
    std::vector<ResourceAccess> result;
    result.reserve(effects.size());
    for (std::size_t i = 0; i < effects.size(); ++i) {
        auto access = function.parameters[i].access;
        if (access == ResourceAccess::read_write) {
            if (effects[i] == 1u) access = ResourceAccess::read;
            if (effects[i] == 2u) access = ResourceAccess::write;
        }
        result.push_back(access);
    }
    return result;
}
} // namespace

PipelineImpl::PipelineImpl(const ComputeCompileRequest &request)
    : prepared{request.prepared}, function{prepared->function},
      parameter_access{compute_accesses(*function)}, block_size{function->effective_block_size()},
      requires_full_threadgroups{prepared->requirements.full_threadgroups}, immutable_bindings{request.immutable_bindings} {}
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
    const auto begin = std::chrono::steady_clock::now();
    auto result = compile_impl(*request);
    if (options.diagnostics) options.diagnostics->backend_lowering_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count();
    return result;
}
// A recording is immutable. Different instantiations may share the AST but
// capture different resources. Keep both identities weak, and only own data
// from preparation (no device, resource lease, borrowed span or diagnostics).
struct DeviceImpl::CachedPreparation {
    std::weak_ptr<const ast::Function> ast;
    std::weak_ptr<const dsl::FunctionBindings> bindings;
    CompileOptions options;
    std::shared_ptr<const compiler::PreparedEntry> prepared;
    std::shared_ptr<const std::vector<ImmutableSpecializationBinding>> immutable_bindings;
};

std::expected<std::shared_ptr<PipelineImpl>, Error> DeviceImpl::compile(const Kernel &kernel, CompileOptions options) {
    const auto &recording = kernel.recording();
    auto key = options;
    key.diagnostics = nullptr;
    ComputeCompileRequest request{.options = options, .captures = kernel.captures()};
    if (recording.ast) {
        std::scoped_lock lock{_preparation_mutex};
        auto it = std::find_if(_preparations.begin(), _preparations.end(), [&](const auto &entry) {
            return entry->options == key && entry->ast.lock() == recording.ast &&
                   !entry->bindings.owner_before(recording.bindings) &&
                   !recording.bindings.owner_before(entry->bindings) &&
                   entry->bindings.lock() == recording.bindings;
        });
        if (it != _preparations.end()) {
            request.prepared = (*it)->prepared;
            request.immutable_bindings = (*it)->immutable_bindings;
            std::rotate(it, it + 1, _preparations.end());
        }
    }
    if (request.prepared) {
        if (options.diagnostics) {
            *options.diagnostics = {};
            options.diagnostics->preparation_cache_hit = true;
        }
        if (auto valid = runes::detail::validate_captures(kernel.captures(), kernel.signature().parameters,
                                                           kernel.parameter_count(), device_id()); !valid)
            return std::unexpected(valid.error());
    } else {
        auto result = runes::detail::prepare_entry(*this, kernel.source(),
            recording.ast ? &kernel.entry_layout() : nullptr, kernel.captures(), kernel.parameter_count(),
            options, recording.diagnostics);
        if (!result) return std::unexpected(result.error());
        request = std::move(*result);
        if (recording.ast) {
            auto entry = std::make_shared<CachedPreparation>(recording.ast, recording.bindings, key,
                                                              request.prepared, request.immutable_bindings);
            std::scoped_lock lock{_preparation_mutex};
            std::erase_if(_preparations, [](const auto &e) { return e->ast.expired(); });
            if (_preparations.size() >= 8) _preparations.erase(_preparations.begin());
            _preparations.push_back(std::move(entry));
        }
    }
    const auto begin = std::chrono::steady_clock::now();
    auto result = compile_impl(request);
    if (options.diagnostics) options.diagnostics->backend_lowering_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count();
    return result;
}
} // namespace runes::rhi
