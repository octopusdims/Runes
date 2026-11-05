#pragma once
#include <chrono>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <runes/dsl/detail/resource_parameter.hpp>

namespace runes::dsl {
template <unsigned Dimensions, typename Definition> class KernelDefinition {
    Recording _recording;
    std::optional<Error> _error;
  public:
    using definition_type = Definition;
    using traits = detail::function_traits<Definition>;
    using args_tuple = typename traits::args_tuple;
    static constexpr unsigned dimensions = Dimensions;
    explicit KernelDefinition(Definition definition) {
        auto body = std::make_shared<ast::Function>();
        body->dimensions = static_cast<std::uint8_t>(Dimensions);
        _recording.function = body;
        try {
            static_assert(std::same_as<typename traits::return_type, void>, "Runes kernel lambdas must return void");
            const auto start = std::chrono::steady_clock::now();
            detail::RecordingContext builder{body};
            detail::BuilderScope scope{builder};
            _recording = builder.recording();
            detail::invoke_kernel<Definition, args_tuple>(definition, builder,
                                                          std::make_index_sequence<traits::arity>{});
            const auto validation = std::chrono::steady_clock::now();
            _recording.diagnostics.recording_ms = std::chrono::duration<double, std::milli>(validation - start).count();
            if (auto valid = ast::validate(*body); !valid) _error = valid.error();
            _recording.diagnostics.validation_ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - validation).count();
        } catch (const detail::BuildFailure &e) {
            _error = e.error();
        } catch (const ast::BuildFailure &e) {
            _error = e.error();
        } catch (const std::exception &e) {
            _error = Error{.code = ErrorCode::invalid_program,
                           .message = std::string{"kernel recording failed: "} + e.what()};
        }
    }
    [[nodiscard]] const Recording &recording() const noexcept { return _recording; }
    [[nodiscard]] const ast::Function &ast_function() const { return *_recording.function; }
    [[nodiscard]] std::shared_ptr<const ast::Function> ast_ptr() const noexcept { return _recording.function; }
    [[nodiscard]] const std::optional<Error> &build_error() const noexcept { return _error; }
    [[nodiscard]] std::string dump_ast() const { return ast::dump(ast_function()); }
};

template <typename Definition> class Kernel1D : public KernelDefinition<1, Definition> {
  public:
    explicit(false) Kernel1D(Definition definition) : KernelDefinition<1, Definition>{std::move(definition)} {}
};
template <typename Definition> Kernel1D(Definition) -> Kernel1D<std::decay_t<Definition>>;

template <typename Definition> class Kernel2D : public KernelDefinition<2, Definition> {
  public:
    explicit(false) Kernel2D(Definition definition) : KernelDefinition<2, Definition>{std::move(definition)} {}
};
template <typename Definition> Kernel2D(Definition) -> Kernel2D<std::decay_t<Definition>>;

template <typename Definition> class Kernel3D : public KernelDefinition<3, Definition> {
  public:
    explicit(false) Kernel3D(Definition definition) : KernelDefinition<3, Definition>{std::move(definition)} {}
};
template <typename Definition> Kernel3D(Definition) -> Kernel3D<std::decay_t<Definition>>;

} // namespace runes::dsl
