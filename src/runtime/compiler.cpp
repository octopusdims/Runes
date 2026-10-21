#include <runes/runtime/rhi/device_interface.hpp>
#include <runes/ir/recorded_function.hpp>
#include <runes/runtime/compute_features.hpp>
#include "../ir/uniformity.hpp"
#include <chrono>

namespace runes::detail {

std::expected<std::shared_ptr<PipelineImpl>, Error>
DeviceImpl::compile(std::shared_ptr<const ir::Function> function, CompileOptions options,
                    std::span<const ir::CapturedResource> captures,
                    std::shared_ptr<const ir::RecordedFunction> recorded) {
    if (options.diagnostics) *options.diagnostics = {};
    if (!function) {
        return std::unexpected(
            Error{.code = ErrorCode::invalid_program, .message = "compute compilation requires a function"});
    }
    if (function->entry != ir::EntryKind::compute) {
        return std::unexpected(
            Error{.code = ErrorCode::invalid_program, .message = "compute compilation requires a compute entry"});
    }
    const auto group = options.initial_threadgroup;
    const auto limits = capabilities();
    if (!group.x || !group.y || !group.z || group.x > limits.max_threadgroup_size_x ||
        group.y > limits.max_threadgroup_size_y || group.z > limits.max_threadgroup_size_z ||
        static_cast<std::uint64_t>(group.x) * group.y > limits.max_threads_per_threadgroup / group.z) {
        return std::unexpected(Error{.code = ErrorCode::invalid_binding,
                                     .message = "initial threadgroup dimensions exceed device limits"});
    }
    std::optional<ir::PreparationDiagnostics> expansion;
    if (recorded) {
        auto entry = ir::finalize_entry(recorded, {.capture_layout = captures});
        if (!entry) return std::unexpected(entry.error());
        function = std::move(entry->function);
        expansion = std::move(entry->diagnostics);
    }
    auto prepared = ir::prepare_function(std::move(function), {.enabled = options.optimize_ir});
    if (!prepared) return std::unexpected(prepared.error());
    if (expansion) {
        prepared->diagnostics.recorded = expansion->recorded;
        prepared->diagnostics.expanded = expansion->expanded;
        prepared->diagnostics.record_validation_ms = expansion->record_validation_ms;
        prepared->diagnostics.expansion_ms = expansion->expansion_ms;
        prepared->diagnostics.finalization_validation_ms = expansion->expanded_validation_ms;
        prepared->diagnostics.expansion_sources = std::move(expansion->expansion_sources);
    }
    for (const auto &dot : prepared->function->tile_dots) {
        if (group.x != dot.group_size || group.y != 1 || group.z != 1)
            return std::unexpected(
                Error{.code = ErrorCode::invalid_binding,
                      .message = "tile dot compilation requires its recorded one-dimensional threadgroup size"});
    }
    if (options.diagnostics) options.diagnostics->preparation = std::move(prepared->diagnostics);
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
    if (result) (*result)->requires_full_threadgroups.store(full_groups, std::memory_order_relaxed);
    if (options.diagnostics)
        options.diagnostics->backend_lowering_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count();
    return result;
}

} // namespace runes::detail
