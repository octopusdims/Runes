#pragma once

#include <concepts>
#include <exception>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>

#include <runes/dsl/arg.hpp>
#include <runes/dsl/stmt.hpp>

namespace runes::dsl {

template<unsigned Dimensions, typename Definition>
class KernelDefinition {
private:
    std::shared_ptr<ir::Function> _function;
    std::optional<Error> _error;

public:
    using definition_type = Definition;
    using traits = detail::function_traits<Definition>;
    using args_tuple = typename traits::args_tuple;
    static constexpr unsigned dimensions = Dimensions;

    explicit KernelDefinition(Definition definition)
        : _function{std::make_shared<ir::Function>()} {
        static_assert(std::is_trivially_copyable_v<Definition>,
                      "kernel captures must be trivially copyable host constants or DSL Callable values; runtime resources must be explicit parameters");
        _function->dimensions = static_cast<std::uint8_t>(Dimensions);
        _function->blocks.push_back(ir::Block{.id = 0});
        _function->entry_block = 0;
        try {
            static_assert(std::same_as<typename traits::return_type, void>,
                          "Runes kernel lambdas must return void");
            detail::FunctionBuilder builder{_function};
            detail::BuilderScope scope{builder};
            detail::invoke_kernel<Definition, args_tuple>(
                definition, builder, std::make_index_sequence<traits::arity>{});
            if (auto result = ir::validate(*_function); !result) { _error = result.error(); }
        } catch (const detail::BuildFailure &failure) {
            _error = failure.error();
        } catch (const std::exception &exception) {
            _error = Error{.code = ErrorCode::invalid_program,
                           .message = std::string{"kernel recording failed: "} + exception.what()};
        }
    }

    [[nodiscard]] const ir::Function &ir_function() const noexcept { return *_function; }
    [[nodiscard]] std::shared_ptr<const ir::Function> ir_ptr() const noexcept { return _function; }
    [[nodiscard]] const std::optional<Error> &build_error() const noexcept { return _error; }
    [[nodiscard]] std::string dump_ir() const { return ir::dump(*_function); }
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

template<typename Signature>
class Callable;

template<typename R, typename... Args>
class Callable<R(Args...)> {
private:
    using function_pointer = R (*)(Args...);
    using object_invoker = R (*)(const void *, Args...);

    const void *_object{nullptr};
    object_invoker _invoke_object{nullptr};
    function_pointer _function{nullptr};

public:
    Callable(const Callable &) = default;
    Callable(Callable &&) noexcept = default;
    Callable &operator=(const Callable &) = default;
    Callable &operator=(Callable &&) noexcept = default;

    template<typename F>
        requires(!std::same_as<std::remove_cvref_t<F>, Callable> &&
                 std::convertible_to<F, function_pointer>)
    explicit(false) Callable(F function)
        : _function{static_cast<function_pointer>(function)} {}

    template<typename F>
        requires(!std::same_as<std::remove_cvref_t<F>, Callable> &&
                 !std::convertible_to<F, function_pointer> &&
                 std::is_lvalue_reference_v<F &&> &&
                 std::invocable<const std::remove_reference_t<F> &, Args...> &&
                 std::convertible_to<
                     std::invoke_result_t<const std::remove_reference_t<F> &, Args...>, R>)
    explicit(false) Callable(F &&function)
        : _object{std::addressof(function)},
          _invoke_object{[](const void *object, Args... args) -> R {
              using function_type = std::remove_reference_t<F>;
              return std::invoke(*static_cast<const function_type *>(object),
                                 std::move(args)...);
          }} {}

    [[nodiscard]] R operator()(Args... args) const {
        if (_function != nullptr) {
            return std::invoke(_function, std::move(args)...);
        }
        if (_invoke_object == nullptr || _object == nullptr) {
            throw std::logic_error{"empty Runes Callable"};
        }
        return _invoke_object(_object, std::move(args)...);
    }
};

} // namespace runes::dsl
