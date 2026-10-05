#pragma once

#include <runes/ir/pipeline.hpp>
#include <runes/runtime/detail/capture.hpp>

namespace runes {

// A runtime signature for language frontends. It goes through the same entry
// preparation and backend validation as the statically typed C++ DSL.
class RecordedKernel {
    std::shared_ptr<const ir::Function> _function;
    std::vector<ir::CapturedResource> _captures;
    std::size_t _explicit_count{};

    RecordedKernel(std::shared_ptr<const ir::Function> function,
                   std::vector<ir::CapturedResource> captures, std::size_t count)
        : _function{std::move(function)}, _captures{std::move(captures)}, _explicit_count{count} {}

public:
    [[nodiscard]] static std::expected<RecordedKernel, Error>
    create(std::shared_ptr<const ir::RecordedFunction> recorded) {
        if (!recorded) return std::unexpected(Error{.code = ErrorCode::invalid_program,
            .message = "recorded kernel is empty"});
        auto prepared = ir::finalize_entry(recorded);
        if (!prepared) return std::unexpected(prepared.error());
        const auto count = prepared->function->parameters.size() - prepared->captures.size();
        return RecordedKernel{std::move(prepared->function), std::move(prepared->captures), count};
    }

    [[nodiscard]] static std::expected<RecordedKernel, Error> create(ir::Function function) {
        if (auto result = ir::validate(function); !result) return std::unexpected(result.error());
        const auto count = function.parameters.size();
        return RecordedKernel{std::make_shared<const ir::Function>(std::move(function)), {}, count};
    }

    [[nodiscard]] const ir::Function &ir_function() const noexcept { return *_function; }
    [[nodiscard]] std::shared_ptr<const ir::Function> ir_ptr() const noexcept { return _function; }
    [[nodiscard]] const auto &captures() const noexcept { return _captures; }
    [[nodiscard]] std::size_t parameter_count() const noexcept { return _explicit_count; }
    [[nodiscard]] std::string dump_ir() const { return ir::dump(*_function); }
};

} // namespace runes
