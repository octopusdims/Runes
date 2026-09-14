#include <runes/runtime/rhi/device_interface.hpp>

namespace runes::detail {

std::expected<std::shared_ptr<PipelineImpl>, Error>
DeviceImpl::compile(std::shared_ptr<const ir::Function> function, CompileOptions options) {
    if (!function) {
        return std::unexpected(Error{.code = ErrorCode::invalid_program,
            .message = "compute compilation requires a function"});
    }
    if (function->entry != ir::EntryKind::compute) {
        return std::unexpected(Error{.code = ErrorCode::invalid_program,
            .message = "compute compilation requires a compute entry"});
    }
    if (auto result = ir::validate(*function); !result) return std::unexpected(result.error());
    return compile_impl(std::move(function), options);
}

} // namespace runes::detail
