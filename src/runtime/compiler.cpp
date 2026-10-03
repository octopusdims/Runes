#include <runes/runtime/rhi/device_interface.hpp>
#include "../ir/uniformity.hpp"
#include <chrono>

namespace runes::detail {

std::expected<std::shared_ptr<PipelineImpl>, Error>
DeviceImpl::compile(std::shared_ptr<const ir::Function> function, CompileOptions options) {
    if (options.diagnostics) *options.diagnostics = {};
    if (!function) {
        return std::unexpected(Error{.code = ErrorCode::invalid_program,
            .message = "compute compilation requires a function"});
    }
    if (function->entry != ir::EntryKind::compute) {
        return std::unexpected(Error{.code = ErrorCode::invalid_program,
            .message = "compute compilation requires a compute entry"});
    }
    const auto group = options.initial_threadgroup;
    const auto limits = capabilities();
    if (!group.x || !group.y || !group.z || group.x > limits.max_threadgroup_size_x ||
        group.y > limits.max_threadgroup_size_y || group.z > limits.max_threadgroup_size_z ||
        static_cast<std::uint64_t>(group.x) * group.y > limits.max_threads_per_threadgroup / group.z) {
        return std::unexpected(Error{.code = ErrorCode::invalid_binding,
            .message = "initial threadgroup dimensions exceed device limits"});
    }
    auto prepared = ir::prepare_function(std::move(function), {.enabled = options.optimize_ir});
    if (!prepared) return std::unexpected(prepared.error());
    if (options.diagnostics) options.diagnostics->preparation = std::move(prepared->diagnostics);
    const auto begin = std::chrono::steady_clock::now();
    const bool full_groups = ir::detail::has_nested_barriers(*prepared->function);
    auto result = compile_impl(std::move(prepared->function), options);
    if (result) (*result)->requires_full_threadgroups.store(full_groups, std::memory_order_relaxed);
    if (options.diagnostics) options.diagnostics->backend_lowering_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count();
    return result;
}

} // namespace runes::detail
