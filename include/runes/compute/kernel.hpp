#pragma once

#include <chrono>
#include <exception>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <runes/dsl/detail/resource_parameter.hpp>
#include <runes/ir/pipeline.hpp>

namespace runes::dsl {

template<unsigned Dimensions, typename Definition>
class KernelDefinition {
private:
    std::shared_ptr<const ir::Function> _function;
    std::shared_ptr<const ir::RecordedFunction> _recorded;
    std::vector<ir::CapturedResource> _captures;
    std::optional<Error> _error;
    ir::PreparationDiagnostics _preparation_diagnostics;

public:
    using definition_type = Definition;
    using traits = detail::function_traits<Definition>;
    using args_tuple = typename traits::args_tuple;
    static constexpr unsigned dimensions = Dimensions;

    explicit KernelDefinition(Definition definition)
        : _function{std::make_shared<ir::Function>()} {
        auto body = std::make_shared<ir::Function>();
        body->dimensions = static_cast<std::uint8_t>(Dimensions);
        body->blocks.push_back(ir::Block{.id = 0});
        body->entry_block = 0;
        _function = body;
        try {
            static_assert(std::same_as<typename traits::return_type, void>,
                          "Runes kernel lambdas must return void");
            const auto recording_start = std::chrono::steady_clock::now();
            detail::FunctionBuilder builder{body};
            detail::BuilderScope scope{builder};
            _recorded = builder.recorded_function();
            detail::invoke_kernel<Definition, args_tuple>(
                definition, builder, std::make_index_sequence<traits::arity>{});
            const double recording_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - recording_start).count();
            _preparation_diagnostics.recording_ms = recording_ms;
            auto result = ir::finalize_entry(_recorded);
            if (!result) { _error = result.error(); }
            else {
                _function = std::move(result->function);
                _captures = std::move(result->captures);
                _preparation_diagnostics = std::move(result->diagnostics);
                _preparation_diagnostics.recording_ms = recording_ms;
            }
        } catch (const detail::BuildFailure &failure) {
            _error = failure.error();
        } catch (const std::exception &exception) {
            _error = Error{.code = ErrorCode::invalid_program,
                           .message = std::string{"kernel recording failed: "} + exception.what()};
        }
    }

    [[nodiscard]] const ir::PreparationDiagnostics &preparation_diagnostics() const noexcept { return _preparation_diagnostics; }
    [[nodiscard]] const ir::Function &ir_function() const noexcept { return *_function; }
    [[nodiscard]] std::shared_ptr<const ir::Function> ir_ptr() const noexcept { return _function; }
    [[nodiscard]] const std::optional<Error> &build_error() const noexcept { return _error; }
    [[nodiscard]] std::string dump_ir() const { return ir::dump(*_function); }
    [[nodiscard]] const ir::RecordedFunction &recorded_ir() const { return *_recorded; }
    [[nodiscard]] std::shared_ptr<const ir::RecordedFunction> recorded_ir_ptr() const { return _recorded; }
    [[nodiscard]] std::string dump_recorded_ir() const { return ir::dump_recorded(*_recorded); }
    [[nodiscard]] const std::vector<ir::CapturedResource> &captures() const noexcept { return _captures; }
};

template<typename Definition>
class Kernel1D : public KernelDefinition<1, Definition> {
public:
    explicit(false) Kernel1D(Definition definition)
        : KernelDefinition<1, Definition>{std::move(definition)} {}
};
template<typename Definition>
Kernel1D(Definition) -> Kernel1D<std::decay_t<Definition>>;

template<typename Definition>
class Kernel2D : public KernelDefinition<2, Definition> {
public:
    explicit(false) Kernel2D(Definition definition)
        : KernelDefinition<2, Definition>{std::move(definition)} {}
};
template<typename Definition>
Kernel2D(Definition) -> Kernel2D<std::decay_t<Definition>>;

template<typename Definition>
class Kernel3D : public KernelDefinition<3, Definition> {
public:
    explicit(false) Kernel3D(Definition definition)
        : KernelDefinition<3, Definition>{std::move(definition)} {}
};
template<typename Definition>
Kernel3D(Definition) -> Kernel3D<std::decay_t<Definition>>;

} // namespace runes::dsl
