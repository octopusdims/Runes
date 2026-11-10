#include <runes/runtime/rhi/device_interface.hpp>
#include <runes/runtime/kernel.hpp>
#include <runes/runtime/capture_binding.hpp>
#include <runes/runtime/rhi/compute_features.hpp>
#include "ir/passes/prepare.hpp"
#include "ir/uniformity.hpp"
#include <chrono>
#include <vector>

namespace runes::rhi {

std::expected<std::shared_ptr<PipelineImpl>, Error> DeviceImpl::compile(std::shared_ptr<const ir::Function> function,
                                                                        CompileOptions options,
                                                                        std::span<const CaptureBinding> captures) {
    return prepare(std::move(function), options, captures, nullptr);
}
std::expected<std::shared_ptr<PipelineImpl>, Error> DeviceImpl::compile(const Kernel &kernel, CompileOptions options) {
    return prepare(kernel.compilation_signature(), options, kernel.captures(), &kernel);
}
std::expected<std::shared_ptr<PipelineImpl>, Error> DeviceImpl::prepare(std::shared_ptr<const ir::Function> function,
                                                                        CompileOptions options,
                                                                        std::span<const CaptureBinding> captures,
                                                                        const Kernel *recorded) {
    if (options.diagnostics) *options.diagnostics = {};
    if (!function) {
        return std::unexpected(
            Error{.code = ErrorCode::invalid_program, .message = "compute compilation requires a function"});
    }
    if (function->entry != runes::EntryKind::compute) {
        return std::unexpected(
            Error{.code = ErrorCode::invalid_program, .message = "compute compilation requires a compute entry"});
    }
    std::optional<ir::TranslationDiagnostics> expansion;
    const auto group = options.initial_threadgroup;
    const auto limits = capabilities();
    if (!group.x || !group.y || !group.z || group.x > limits.max_threadgroup_size_x ||
        group.y > limits.max_threadgroup_size_y || group.z > limits.max_threadgroup_size_z ||
        static_cast<std::uint64_t>(group.x) * group.y > limits.max_threads_per_threadgroup / group.z) {
        return std::unexpected(Error{.code = ErrorCode::invalid_binding,
                                     .message = "initial threadgroup dimensions exceed device limits"});
    }
    std::vector<ir::ImmutableBufferFacts> immutable_buffers;
    std::vector<ImmutableSpecializationBinding> immutable_bindings;
    std::size_t remaining = options.immutable_fact_bytes;
    std::size_t skipped_facts{};
    options.preparation_identity = 0xcbf29ce484222325ull;
    const auto mix = [&](std::uint64_t value) {
        for (unsigned byte = 0; byte < 8; ++byte) {
            options.preparation_identity ^= (value >> (byte * 8)) & 255u;
            options.preparation_identity *= 0x100000001b3ull;
        }
    };
    mix(10); // Shared preparation policy: structured region expression reuse.
    mix(options.eliminate_dead_private_writes);
    mix(options.reuse_region_expressions);
    mix(options.immutable_fact_bytes);
    mix(options.max_specializations_per_region);
    mix(options.max_added_nodes);
    mix(options.max_added_statements);
    mix(options.max_growth_percent);
    for (const auto &capture : captures) {
        if (capture.descriptor.kind != runes::ParameterKind::buffer) continue;
        const auto buffer = std::dynamic_pointer_cast<BufferState>(capture.resource);
        if (!buffer || !buffer->is_immutable()) continue;
        if (capture.parameter_index >= function->parameters.size() || capture.device_id != device_id() ||
            buffer->device_id != device_id() ||
            function->parameters[capture.parameter_index].access != runes::ResourceAccess::read ||
            function->parameters[capture.parameter_index].element_type != buffer->type)
            return std::unexpected(Error{.code = ErrorCode::invalid_binding,
                                         .message = "immutable capture does not match a read-only parameter"});
        if (!buffer->has_immutable_contents()) continue;
        const auto words = buffer->immutable_words();
        // Facts are an optional optimization input, bounded independently of
        // immutable storage size. Native runtime reads remain the fallback.
        if (words.size_bytes() > remaining) {
            ++skipped_facts;
            continue;
        }
        mix(capture.parameter_index);
        mix(static_cast<unsigned>(buffer->type.scalar));
        mix(buffer->type.lanes);
        mix(buffer->type.columns);
        mix(buffer->count);
        for (const auto word : words) mix(word);
        immutable_buffers.push_back(
            {capture.parameter_index, buffer->type, buffer->count, {words.begin(), words.end()}});
        if (options.optimize_ir)
            immutable_bindings.push_back(
                {capture.parameter_index, buffer->type, buffer->count, buffer->element_size, buffer});
        remaining -= words.size_bytes();
    }
    if (recorded && recorded->recording().ast) {
        auto entry = ir::lower_entry(recorded->recording().ast, {.specialize_calls = options.optimize_ir,
                                                                 .layout = &recorded->entry_layout(),
                                                                 .immutable_buffers = immutable_buffers});
        if (!entry) return std::unexpected(entry.error());
        function = std::move(entry->function);
        expansion = std::move(entry->diagnostics);
    }
    const ir::OptimizationOptions optimization{.enabled = options.optimize_ir,
                                                .eliminate_dead_private_writes = options.eliminate_dead_private_writes,
                                                .reuse_region_expressions = options.reuse_region_expressions,
                                                .immutable_buffers = immutable_buffers,
                                                .immutable_fact_bytes = options.immutable_fact_bytes,
                                                .max_specializations_per_region = options.max_specializations_per_region,
                                                .max_added_nodes = options.max_added_nodes,
                                                .max_added_statements = options.max_added_statements,
                                                .max_growth_percent = options.max_growth_percent};
    auto prepared = expansion ? ir::detail::prepare_validated_function(std::move(function), optimization,
                                                                       expansion->expanded)
                              : ir::prepare_function(std::move(function), optimization);
    if (!prepared) return std::unexpected(prepared.error());
    prepared->diagnostics.optimizations.budget_fallbacks += skipped_facts;
    if (skipped_facts)
        prepared->diagnostics.optimizations.fallbacks.push_back(
            {"immutable capture exceeds remaining fact budget", skipped_facts});
    for (const auto &dot : prepared->function->tile_dots) {
        if (group.x != dot.group_size || group.y != 1 || group.z != 1)
            return std::unexpected(
                Error{.code = ErrorCode::invalid_binding,
                      .message = "tile dot compilation requires its recorded one-dimensional threadgroup size"});
    }
    if (options.diagnostics) {
        auto &diagnostics = options.diagnostics->preparation;
        diagnostics.merge(std::move(prepared->diagnostics));
        if (expansion) {
            diagnostics.merge(std::move(*expansion));
            diagnostics.recording_ms = recorded->recording().diagnostics.recording_ms;
        }
    }
    // Leave ordinary kernels on their existing path; optional capability
    // discovery is only required when prepared IR actually contains subgroups.
    if (ir::has_subgroup_nodes(*prepared->function)) {
        auto queried = extension(ComputeFeaturesExtension::extension_name);
        if (!queried) return std::unexpected(queried.error());
        const auto features = std::dynamic_pointer_cast<ComputeFeaturesExtension>(*queried);
        if (!features)
            return std::unexpected(Error{.code = ErrorCode::invalid_program,
                                         .message = "compute feature extension has an incompatible type"});
        for (const auto &node : prepared->function->nodes) {
            if (!ir::is_subgroup_node(node.kind)) continue;
            const auto &subgroup = features->features.subgroup;
            const auto &feature = node.kind == ir::NodeKind::subgroup_size      ? subgroup.size_query
                                  : node.kind == ir::NodeKind::subgroup_lane_id ? subgroup.lane_id_query
                                                                                : subgroup.sum_f32;
            if (!feature.known || !feature.supported || !feature.enabled || !feature.lowered)
                return std::unexpected(
                    Error{.code = ErrorCode::unsupported,
                          .message = "requested native subgroup operation is unavailable on this backend",
                          .location = node.location,
                          .node_id = node.id});
        }
    }
    const auto begin = std::chrono::steady_clock::now();
    const bool full_groups = ir::detail::requires_full_threadgroups(*prepared->function);
    auto result = compile_captured_impl(std::move(prepared->function), options, captures);
    if (result) {
        if (!immutable_bindings.empty()) {
            auto bindings =
                std::make_shared<const std::vector<ImmutableSpecializationBinding>>(std::move(immutable_bindings));
            std::shared_ptr<const std::vector<ImmutableSpecializationBinding>> empty;
            std::atomic_compare_exchange_strong_explicit(&(*result)->immutable_bindings, &empty, std::move(bindings),
                                                         std::memory_order_acq_rel, std::memory_order_acquire);
        }
        (*result)->requires_full_threadgroups.store(full_groups, std::memory_order_relaxed);
    }
    if (options.diagnostics)
        options.diagnostics->backend_lowering_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count();
    return result;
}

} // namespace runes::rhi
