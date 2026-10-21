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
#include <runes/dsl/detail/resource_parameter.hpp>
#include <runes/dsl/detail/callable_struct.hpp>
#include <runes/dsl/stmt.hpp>
#include <runes/raytracing/ray.hpp>
#include <runes/raytracing/hit.hpp>

namespace runes::ad::detail { struct CallableAccess; }

namespace runes::dsl {

namespace detail {

template<typename T, bool = is_dsl_value_v<T>>
struct native_callable_type { using type = std::remove_cvref_t<T>; };
template<typename T>
struct native_callable_type<T, true> { using type = dsl_value_type_t<T>; };
template<typename T> using native_callable_type_t = typename native_callable_type<T>::type;

template<typename T>
inline constexpr bool callable_resource_v = is_buffer_arg<std::remove_cvref_t<T>>::value ||
    is_texture_arg<std::remove_cvref_t<T>>::value || is_uniform_arg<std::remove_cvref_t<T>>::value ||
    std::same_as<std::remove_cvref_t<T>, SamplerRef> || std::same_as<std::remove_cvref_t<T>, AccelRef>;

template<typename R> std::vector<ir::Type> callable_return_types() {
    using T = native_callable_type_t<R>;
    static_assert(!std::is_reference_v<R>, "Callable cannot return a device reference");
    if constexpr (std::is_void_v<T>) { return {}; }
    else if constexpr (callable_struct<T>::value) { return callable_struct<T>::types(); }
    else { static_assert(DslPrimitive<T>, "Callable returns must be DSL primitives, Struct, or void"); return {ir::type_of<T>()}; }
}

template<typename R, typename Value>
void record_callable_return(FunctionBuilder &builder, Value &&value) {
    using T = native_callable_type_t<R>;
    if constexpr (DslRecord<T>) {
        builder.return_values(callable_struct<T>::nodes(as_value<T>(std::forward<Value>(value))));
    } else if constexpr (callable_struct<T>::value) {
        static_assert(std::same_as<T, std::remove_cvref_t<Value>>, "Callable Struct return type mismatch");
        builder.return_values(callable_struct<T>::nodes(std::forward<Value>(value)));
    } else {
        auto expression = as_value<T>(std::forward<Value>(value));
        builder.return_values({expression.node()});
    }
}

struct CallablePlaceholder {
    std::vector<ir::NodeId> nodes;
    std::uint32_t resource{0};
    std::shared_ptr<void> reference_proxy;
};

template<typename Formal, bool = DslData<native_callable_type_t<Formal>>>
struct default_callable_definition_argument { using type = native_callable_type_t<Formal>; };
template<typename Formal>
struct default_callable_definition_argument<Formal, true> {
    using value = Value<native_callable_type_t<Formal>>;
    using type = std::conditional_t<std::is_lvalue_reference_v<Formal> &&
                                       !std::is_const_v<std::remove_reference_t<Formal>>,
                                    Var<native_callable_type_t<Formal>> &, value>;
};
template<typename Definition, typename = void>
struct has_callable_definition_traits : std::false_type {};
template<typename Definition>
struct has_callable_definition_traits<Definition, std::void_t<decltype(&Definition::operator())>> : std::true_type {};
template<typename Definition, typename Tuple, bool = has_callable_definition_traits<Definition>::value>
struct callable_definition_parameters;
template<typename Definition, typename... Formal>
struct callable_definition_parameters<Definition, std::tuple<Formal...>, false> {
    using type = std::tuple<typename default_callable_definition_argument<Formal>::type...>;
};
template<typename Definition, typename... Formal>
struct callable_definition_parameters<Definition, std::tuple<Formal...>, true> {
    using type = typename function_traits<Definition>::declared_args_tuple;
};
template<typename Result, typename... Actual, typename... Formal>
struct callable_definition_parameters<Result (*)(Actual...), std::tuple<Formal...>, false> {
    using type = std::tuple<Actual...>;
};
template<typename Result, typename... Actual, typename... Formal>
struct callable_definition_parameters<Result (*)(Actual...) noexcept, std::tuple<Formal...>, false>
    : callable_definition_parameters<Result (*)(Actual...), std::tuple<Formal...>> {};

template<typename Formal, typename Declared>
CallablePlaceholder callable_placeholder(FunctionBuilder &builder) {
    using T = native_callable_type_t<Formal>;
    using D = std::remove_cvref_t<Declared>;
    CallablePlaceholder placeholder;
    if constexpr (callable_resource_v<T>) {
        static_assert(std::same_as<T, D>, "Callable resource definition must match its signature");
        placeholder.resource = static_cast<std::uint32_t>(builder.function().parameters.size());
        (void)make_placeholder<T>(builder, placeholder.resource);
        builder.add_resource_parameter(placeholder.resource);
    } else if constexpr (callable_struct<T>::value) {
        using Wrapped = decltype(callable_struct<T>::wrap(builder, placeholder.nodes));
        static_assert(!std::is_reference_v<Formal> && std::same_as<Wrapped, D>,
                      "Callable aggregate parameters are passed by value");
        for (auto type : callable_struct<T>::types()) { placeholder.nodes.push_back(builder.add_value_parameter(type, false)); }
    } else {
        static_assert(DslPrimitive<T> && is_dsl_value_v<D>,
                      "Callable definitions use Value<T> values and Var<T>& references");
        static_assert(std::same_as<T, dsl_value_type_t<D>>, "Callable value definition type mismatch");
        constexpr bool reference = std::is_lvalue_reference_v<Formal> && !std::is_const_v<std::remove_reference_t<Formal>>;
        static_assert(!reference || (std::is_lvalue_reference_v<Declared> && is_var_v<D> &&
                                     !std::is_const_v<std::remove_reference_t<Declared>>),
                      "Callable reference definitions require mutable Var<T>& parameters");
        static_assert(reference || is_value_v<D>,
                      "Callable value definitions require immutable Value<T> parameters");
        auto node = builder.add_value_parameter(ir::type_of<T>(), reference);
        placeholder.nodes.push_back(node);
        if constexpr (std::is_lvalue_reference_v<Declared>) {
            if constexpr (is_var_v<D>) { placeholder.reference_proxy = std::make_shared<Var<T>>(adopt_var<T>(builder, node)); }
            else { placeholder.reference_proxy = std::make_shared<Value<T>>(adopt_value<T>(builder, node)); }
        }
    }
    return placeholder;
}

template<typename Declared, typename Formal>
decltype(auto) callable_definition_argument(FunctionBuilder &builder, CallablePlaceholder &placeholder) {
    using T = native_callable_type_t<Formal>;
    using D = std::remove_cvref_t<Declared>;
    if constexpr (callable_resource_v<T>) { return T{builder, placeholder.resource, std::in_place}; }
    else if constexpr (callable_struct<T>::value) { return callable_struct<T>::wrap(builder, placeholder.nodes); }
    else if constexpr (std::is_lvalue_reference_v<Declared>) { return *static_cast<D *>(placeholder.reference_proxy.get()); }
    else if constexpr (is_value_v<D>) { return adopt_value<T>(builder, placeholder.nodes[0]); }
    else { static_assert(is_value_v<D>, "value formals must be Value<T>"); }
}

template<typename Formal, typename Actual>
void callable_argument(FunctionBuilder &builder, std::vector<ir::CallArgument> &arguments, Actual &&actual) {
    using T = native_callable_type_t<Formal>;
    if constexpr (callable_resource_v<T>) {
        T proxy = std::forward<Actual>(actual);
        if (&proxy.builder() != &builder) {
            throw BuildFailure{Error{.code = ErrorCode::invalid_program,
                                     .message = "Callable resource belongs to another recording context"}};
        }
        arguments.push_back({ir::PassingMode::resource, ir::invalid_node, proxy.parameter()});
    } else if constexpr (DslRecord<T>) {
        const auto snapshot = as_value<T>(std::forward<Actual>(actual));
        for (auto node : callable_struct<T>::nodes(snapshot)) arguments.push_back({ir::PassingMode::value, node, 0});
    } else if constexpr (callable_struct<T>::value) {
        static_assert(std::same_as<T, std::remove_cvref_t<Actual>>, "Callable Struct argument type mismatch");
        for (auto node : callable_struct<T>::nodes(actual)) { arguments.push_back({ir::PassingMode::value, node, 0}); }
    } else {
        constexpr bool reference = std::is_lvalue_reference_v<Formal> && !std::is_const_v<std::remove_reference_t<Formal>>;
        if constexpr (reference) {
            static_assert(is_var_v<Actual> && std::is_lvalue_reference_v<Actual &&> &&
                          !std::is_const_v<std::remove_reference_t<Actual>>,
                          "Callable reference arguments require mutable Var lvalues");
            arguments.push_back({ir::PassingMode::reference, actual.node(), 0});
        } else {
            auto expression = as_value<T>(std::forward<Actual>(actual));
            arguments.push_back({ir::PassingMode::value, expression.node(), 0});
        }
    }
}

template<typename T> struct deduced_callable_argument {
    using native = native_callable_type_t<T>;
    using type = std::conditional_t<std::is_lvalue_reference_v<T> &&
                                        !std::is_const_v<std::remove_reference_t<T>> && is_var_v<T>, native &, native>;
};
template<typename Definition, typename Tuple> struct deduced_callable_signature;
template<typename Definition, typename... Args>
struct deduced_callable_signature<Definition, std::tuple<Args...>> {
    static_assert(!std::is_reference_v<typename function_traits<Definition>::return_type>,
                  "Callable cannot return a device reference");
    using type = native_callable_type_t<typename function_traits<Definition>::return_type>(
        typename deduced_callable_argument<Args>::type...);
};
template<typename Definition>
using deduced_callable_signature_t = typename deduced_callable_signature<Definition,
    typename function_traits<Definition>::declared_args_tuple>::type;

} // namespace detail

template<typename Signature> class Callable;

template<typename R, typename... Args>
class Callable<R(Args...)> {
    friend struct runes::ad::detail::CallableAccess;
    static_assert(!std::is_reference_v<R>, "Callable cannot return a device reference");
    static_assert(!detail::is_var_v<R>, "Callable returns immutable Values, not mutable Vars");
    static_assert(((!detail::is_var_v<Args> || std::is_lvalue_reference_v<Args>) && ...),
                  "Callable Var parameters must be explicit mutable references");
    static_assert(((!std::is_reference_v<Args> ||
                    (std::is_lvalue_reference_v<Args> &&
                     !std::is_const_v<std::remove_reference_t<Args>> &&
                     DslPrimitive<detail::native_callable_type_t<Args>>)) && ...),
                  "Callable references require mutable primitive T& signatures");
    std::shared_ptr<const ir::RecordedFunction> _recorded;
    std::optional<Error> _error;

    template<typename Definition, std::size_t... I>
    void record(Definition &definition, detail::FunctionBuilder &builder, std::index_sequence<I...>) {
        using declared = typename detail::callable_definition_parameters<Definition, std::tuple<Args...>>::type;
        static_assert(std::tuple_size_v<declared> == sizeof...(Args), "Callable definition arity mismatch");
        std::array<detail::CallablePlaceholder, sizeof...(Args)> placeholders{
            detail::callable_placeholder<Args, std::tuple_element_t<I, declared>>(builder)...};
        using host_result = decltype(definition(
            detail::callable_definition_argument<std::tuple_element_t<I, declared>, Args>(builder, placeholders[I])...));
        static_assert(!std::is_reference_v<host_result>, "Callable cannot return a device reference");
        // Value formals are immutable handles; references alone expose storage.
        if constexpr (std::is_void_v<host_result>) {
            definition(detail::callable_definition_argument<std::tuple_element_t<I, declared>, Args>(builder, placeholders[I])...);
        } else {
            static_assert(!std::is_void_v<R>, "void Callable definition must return void");
            auto result = definition(detail::callable_definition_argument<std::tuple_element_t<I, declared>, Args>(builder, placeholders[I])...);
            detail::record_callable_return<R>(builder, std::move(result));
        }
    }
public:
    Callable() = default;
    Callable(const Callable &) = default;
    Callable(Callable &&) noexcept = default;
    Callable &operator=(const Callable &) = default;
    Callable &operator=(Callable &&) noexcept = default;

    template<typename Definition> requires(!std::same_as<std::remove_cvref_t<Definition>, Callable>)
    explicit(false) Callable(Definition definition) {
        auto body = std::make_shared<ir::Function>();
        body->name = "callable";
        body->blocks.push_back({0, {}});
        try {
            detail::FunctionBuilder builder{body};
            detail::BuilderScope scope{builder};
            builder.set_callable(detail::callable_return_types<R>());
            _recorded = builder.recorded_function();
            record(definition, builder, std::index_sequence_for<Args...>{});
            if (auto valid = ir::validate_recorded(*_recorded); !valid) { _error = valid.error(); }
        } catch (const detail::BuildFailure &e) { _error = e.error(); }
        catch (const std::exception &e) {
            _error = Error{.code = ErrorCode::invalid_program,
                           .message = std::string{"Callable recording failed: "} + e.what()};
        }
    }

    template<typename... Actual> requires(sizeof...(Actual) == sizeof...(Args))
    [[nodiscard]] auto operator()(Actual &&...actual) const {
        return call_at(std::source_location::current(), std::forward<Actual>(actual)...);
    }

    template<typename... Actual> requires(sizeof...(Actual) == sizeof...(Args))
    [[nodiscard]] auto call_at(std::source_location where, Actual &&...actual) const {
        if (_error) { throw detail::BuildFailure{*_error}; }
        if (!_recorded) {
            throw detail::BuildFailure{Error{.code = ErrorCode::invalid_program, .message = "empty Callable"}};
        }
        auto &builder = detail::FunctionBuilder::current();
        std::vector<ir::CallArgument> arguments;
        (detail::callable_argument<Args>(builder, arguments, std::forward<Actual>(actual)), ...);
        auto results = builder.call(_recorded, std::move(arguments), SourceLocation::current(where));
        using T = detail::native_callable_type_t<R>;
        if constexpr (std::is_void_v<T>) { return; }
        else if constexpr (detail::callable_struct<T>::value) { return detail::callable_struct<T>::wrap(builder, results); }
        else { return detail::adopt_value<T>(builder, results[0]); }
    }

    [[nodiscard]] const std::optional<Error> &build_error() const noexcept { return _error; }
    [[nodiscard]] const ir::RecordedFunction &recorded_ir() const { return *_recorded; }
    [[nodiscard]] std::shared_ptr<const ir::RecordedFunction> recorded_ir_ptr() const { return _recorded; }
    [[nodiscard]] std::string dump_ir() const { return _recorded ? ir::dump_recorded(*_recorded) : "<empty Callable>"; }
    [[nodiscard]] std::string dump_recorded_ir() const { return dump_ir(); }
    [[nodiscard]] const std::vector<ir::CapturedResource> &captures() const {
        static const std::vector<ir::CapturedResource> empty;
        return _recorded ? _recorded->captures : empty;
    }
};

template<typename Definition>
Callable(Definition) -> Callable<detail::deduced_callable_signature_t<Definition>>;

template<DslData... T>
inline void return_at(SourceLocation location, const Struct<T...> &value) {
    auto &builder = detail::FunctionBuilder::current();
    builder.return_values(detail::callable_struct<Struct<T...>>::nodes(value), std::move(location));
}

template<DslData... T>
inline void return_(const Struct<T...> &value,
                    const std::source_location &where = std::source_location::current()) {
    return_at(SourceLocation::current(where), value);
}

template <DslRecord R>
inline void return_at(SourceLocation location, const Value<R> &value) {
    auto &builder = detail::FunctionBuilder::current();
    builder.return_values(detail::callable_struct<R>::nodes(value), std::move(location));
}
template <DslRecord R>
inline void return_(const Value<R> &value, const std::source_location &where = std::source_location::current()) {
    return_at(SourceLocation::current(where), value);
}

} // namespace runes::dsl
