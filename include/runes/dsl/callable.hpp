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
#include <runes/dsl/resource_parameter.hpp>
#include <runes/dsl/struct.hpp>
#include <runes/dsl/stmt.hpp>

namespace runes::ad::detail {
struct CallableAccess;
}

namespace runes::dsl {

namespace detail {

template <typename T, bool = is_dsl_value_v<T>> struct native_callable_type {
    using type = std::remove_cvref_t<T>;
};
template <typename T> struct native_callable_type<T, true> {
    using type = dsl_value_type_t<T>;
};
template <typename T> using native_callable_type_t = typename native_callable_type<T>::type;

template <typename T>
inline constexpr bool callable_resource_v =
    is_buffer_arg<std::remove_cvref_t<T>>::value || is_texture_arg<std::remove_cvref_t<T>>::value ||
    is_uniform_arg<std::remove_cvref_t<T>>::value || std::same_as<std::remove_cvref_t<T>, SamplerRef> ||
    std::same_as<std::remove_cvref_t<T>, AccelRef>;

template <typename R> std::vector<runes::Type> callable_return_types() {
    using T = native_callable_type_t<R>;
    static_assert(!std::is_reference_v<R>, "Callable cannot return a device reference");
    if constexpr (std::is_void_v<T>) {
        return {};
    } else {
        static_assert(DataType<T>, "Callable returns must be registered data, Struct, or void");
        return {runes::type_of<T>()};
    }
}

template <typename R, typename Value> void record_callable_return(Recorder &builder, Value &&value) {
    using T = native_callable_type_t<R>;
    auto expression = as_value<T>(std::forward<Value>(value));
    builder.return_values({expression.node()});
}

struct CallablePlaceholder {
    ast::ExprId node{ast::invalid_expr};
    std::uint32_t resource{0};
    std::shared_ptr<void> reference_proxy;
};

template <typename Formal, bool = DataType<native_callable_type_t<Formal>>>
struct default_callable_definition_argument {
    using type = native_callable_type_t<Formal>;
};
template <typename Formal> struct default_callable_definition_argument<Formal, true> {
    using value = Value<native_callable_type_t<Formal>>;
    using type =
        std::conditional_t<std::is_lvalue_reference_v<Formal> && !std::is_const_v<std::remove_reference_t<Formal>>,
                           Var<native_callable_type_t<Formal>> &, value>;
};
template <typename Definition, typename = void> struct has_callable_definition_traits : std::false_type {};
template <typename Definition>
struct has_callable_definition_traits<Definition, std::void_t<decltype(&Definition::operator())>> : std::true_type {};
template <typename Definition, typename Tuple, bool = has_callable_definition_traits<Definition>::value>
struct callable_definition_parameters;
template <typename Definition, typename... Formal>
struct callable_definition_parameters<Definition, std::tuple<Formal...>, false> {
    using type = std::tuple<typename default_callable_definition_argument<Formal>::type...>;
};
template <typename Definition, typename... Formal>
struct callable_definition_parameters<Definition, std::tuple<Formal...>, true> {
    using type = typename function_traits<Definition>::declared_args_tuple;
};
template <typename Result, typename... Actual, typename... Formal>
struct callable_definition_parameters<Result (*)(Actual...), std::tuple<Formal...>, false> {
    using type = std::tuple<Actual...>;
};
template <typename Result, typename... Actual, typename... Formal>
struct callable_definition_parameters<Result (*)(Actual...) noexcept, std::tuple<Formal...>, false>
    : callable_definition_parameters<Result (*)(Actual...), std::tuple<Formal...>> {};

// Expand groups into ordinary Callable value/resource formals. The callee
// never owns dispatch data or captures the caller's runtime allocations.
template <typename Proxy> Proxy callable_group_member(Recorder &builder) {
    if constexpr (is_binding_group<Proxy>::value) {
        return Proxy{std::in_place, [&]<typename Field>(const char *) { return callable_group_member<Field>(builder); }};
    } else if constexpr (is_value_v<Proxy>) {
        using T = dsl_value_type_t<Proxy>;
        return adopt_value<T>(builder, builder.add_value_parameter(type_of<T>(), false));
    } else {
        auto proxy = make_placeholder<Proxy>(builder);
        builder.add_resource_parameter(proxy.parameter());
        return proxy;
    }
}

template <typename Formal, typename Declared> CallablePlaceholder callable_placeholder(Recorder &builder) {
    using T = native_callable_type_t<Formal>;
    using D = std::remove_cvref_t<Declared>;
    CallablePlaceholder placeholder;
    if constexpr (is_binding_group<T>::value) {
        static_assert(std::same_as<T, D>, "Callable binding group must match its signature");
        placeholder.reference_proxy = std::make_shared<T>(callable_group_member<T>(builder));
    } else if constexpr (callable_resource_v<T>) {
        static_assert(std::same_as<T, D>, "Callable resource definition must match its signature");
        placeholder.resource = static_cast<std::uint32_t>(builder.function().parameters.size());
        (void)make_placeholder<T>(builder);
        builder.add_resource_parameter(placeholder.resource);
    } else {
        static_assert(DataType<T> && is_dsl_value_v<D>,
                      "Callable definitions use Value<T> values and Var<T>& references");
        static_assert(std::same_as<T, dsl_value_type_t<D>>, "Callable value definition type mismatch");
        constexpr bool reference =
            std::is_lvalue_reference_v<Formal> && !std::is_const_v<std::remove_reference_t<Formal>>;
        static_assert(!reference || (std::is_lvalue_reference_v<Declared> && std::same_as<D, Var<T>> &&
                                     !std::is_const_v<std::remove_reference_t<Declared>>),
                      "Callable reference definitions require mutable Var<T>& parameters");
        // A lane proxy can supply a scalar argument, but cannot represent a
        // formal. The erased reference must contain exactly the declared type.
        static_assert(reference || std::same_as<D, Value<T>>,
                      "Callable value definitions require immutable Value<T> parameters");
        auto node = builder.add_value_parameter(runes::type_of<T>(), reference);
        placeholder.node = node;
        if constexpr (std::is_lvalue_reference_v<Declared>) {
            if constexpr (is_var_v<D>) {
                placeholder.reference_proxy = std::make_shared<D>(adopt_var<T>(builder, node));
            } else {
                placeholder.reference_proxy = std::make_shared<D>(adopt_value<T>(builder, node));
            }
        }
    }
    return placeholder;
}

template <typename Declared, typename Formal>
decltype(auto) callable_definition_argument(Recorder &builder, CallablePlaceholder &placeholder) {
    using T = native_callable_type_t<Formal>;
    using D = std::remove_cvref_t<Declared>;
    if constexpr (is_binding_group<T>::value) {
        return *static_cast<const T *>(placeholder.reference_proxy.get());
    } else if constexpr (callable_resource_v<T>) {
        return T{builder, placeholder.resource, std::in_place};
    } else if constexpr (std::is_lvalue_reference_v<Declared>) {
        return *static_cast<D *>(placeholder.reference_proxy.get());
    } else if constexpr (is_value_v<D>) {
        return adopt_value<T>(builder, placeholder.node);
    } else {
        static_assert(is_value_v<D>, "value formals must be Value<T>");
    }
}

template <typename Formal, typename Actual>
void callable_argument(Recorder &builder, std::vector<ast::CallArgument> &arguments, Actual &&actual) {
    using T = native_callable_type_t<Formal>;
    if constexpr (is_binding_group<T>::value) {
        static_assert(std::same_as<T, std::remove_cvref_t<Actual>>, "Callable binding group type mismatch");
        actual.visit_bindings([&](const auto &field) {
            callable_argument<std::remove_cvref_t<decltype(field)>>(builder, arguments, field);
        });
    } else if constexpr (callable_resource_v<T>) {
        T proxy = std::forward<Actual>(actual);
        if (&proxy.builder() != &builder) {
            throw BuildFailure{Error{.code = ErrorCode::invalid_program,
                                     .message = "Callable resource belongs to another recording context"}};
        }
        arguments.push_back({ast::PassingMode::resource, ast::invalid_expr, proxy.parameter()});
    } else {
        constexpr bool reference =
            std::is_lvalue_reference_v<Formal> && !std::is_const_v<std::remove_reference_t<Formal>>;
        if constexpr (reference) {
            static_assert(is_var_v<Actual> && std::is_lvalue_reference_v<Actual &&> &&
                              !std::is_const_v<std::remove_reference_t<Actual>>,
                          "Callable reference arguments require mutable Var lvalues");
            arguments.push_back({ast::PassingMode::reference, actual.node(), 0});
        } else {
            auto expression = as_value<T>(std::forward<Actual>(actual));
            arguments.push_back({ast::PassingMode::value, expression.node(), 0});
        }
    }
}

template <typename T> struct deduced_callable_argument {
    using native = native_callable_type_t<T>;
    using type =
        std::conditional_t<std::is_lvalue_reference_v<T> && !std::is_const_v<std::remove_reference_t<T>> && is_var_v<T>,
                           native &, native>;
};
template <typename Definition, typename Tuple> struct deduced_callable_signature;
template <typename Definition, typename... Args> struct deduced_callable_signature<Definition, std::tuple<Args...>> {
    static_assert(!std::is_reference_v<typename function_traits<Definition>::return_type>,
                  "Callable cannot return a device reference");
    using type = native_callable_type_t<typename function_traits<Definition>::return_type>(
        typename deduced_callable_argument<Args>::type...);
};
template <typename Definition>
using deduced_callable_signature_t =
    typename deduced_callable_signature<Definition, typename function_traits<Definition>::declared_args_tuple>::type;

} // namespace detail

template <typename Signature> class Callable;

template <typename R, typename... Args> class Callable<R(Args...)> {
    friend struct runes::ad::detail::CallableAccess;
    static_assert(!std::is_reference_v<R>, "Callable cannot return a device reference");
    static_assert(!detail::is_var_v<R>, "Callable returns immutable Values, not mutable Vars");
    static_assert(((!detail::is_var_v<Args> || std::is_lvalue_reference_v<Args>) && ...),
                  "Callable Var parameters must be explicit mutable references");
    static_assert(((!std::is_reference_v<Args> ||
                    (std::is_lvalue_reference_v<Args> && !std::is_const_v<std::remove_reference_t<Args>> &&
                     DataType<detail::native_callable_type_t<Args>>)) &&
                   ...),
                  "Callable references require mutable data T& signatures");
    Function _recording;
    std::optional<CallPolicy> _policy;
    std::optional<Error> _error;

    // A fixed parameter list permits a trailing default source_location even
    // for generic callables. Borrow each actual just for this full-expression.
    // Defer conversion until the call so references, group expansion, argument
    // order and the checks in callable_argument stay identical to call_at.
    template <typename Formal> class Argument {
        const void *_value;
        void (*_append)(detail::Recorder &, std::vector<ast::CallArgument> &, const void *);

      public:
        template <typename Actual>
        Argument(Actual &&value)
            : _value{std::addressof(value)},
              _append{[](detail::Recorder &builder, std::vector<ast::CallArgument> &arguments, const void *ptr) {
                  // Restore exactly the cv/ref type that supplied the address.
                  auto *actual = static_cast<std::remove_reference_t<Actual> *>(const_cast<void *>(ptr));
                  detail::callable_argument<Formal>(builder, arguments, std::forward<Actual>(*actual));
              }} {}
        void append(detail::Recorder &builder, std::vector<ast::CallArgument> &arguments) const {
            _append(builder, arguments, _value);
        }
    };

    template <typename Definition, std::size_t... I>
    void record(Definition &definition, detail::Recorder &builder, std::index_sequence<I...>) {
        using declared = typename detail::callable_definition_parameters<Definition, std::tuple<Args...>>::type;
        static_assert(std::tuple_size_v<declared> == sizeof...(Args), "Callable definition arity mismatch");
        std::array<detail::CallablePlaceholder, sizeof...(Args)> placeholders{
            detail::callable_placeholder<Args, std::tuple_element_t<I, declared>>(builder)...};
        using host_result =
            decltype(definition(detail::callable_definition_argument<std::tuple_element_t<I, declared>, Args>(
                builder, placeholders[I])...));
        static_assert(!std::is_reference_v<host_result>, "Callable cannot return a device reference");
        // Value formals are immutable handles; references alone expose storage.
        if constexpr (std::is_void_v<host_result>) {
            definition(detail::callable_definition_argument<std::tuple_element_t<I, declared>, Args>(
                builder, placeholders[I])...);
        } else {
            static_assert(!std::is_void_v<R>, "void Callable definition must return void");
            auto result = definition(detail::callable_definition_argument<std::tuple_element_t<I, declared>, Args>(
                builder, placeholders[I])...);
            detail::record_callable_return<R>(builder, std::move(result));
        }
    }

  public:
    Callable() = default;
    [[nodiscard]] Callable with_policy(CallPolicy policy) const {
        auto result = *this;
        result._policy = policy;
        return result;
    }
    Callable(const Callable &) = default;
    Callable(Callable &&) noexcept = default;
    Callable &operator=(const Callable &) = default;
    Callable &operator=(Callable &&) noexcept = default;

    template <typename Definition>
        requires(!std::same_as<std::remove_cvref_t<Definition>, Callable>)
    explicit(false) Callable(Definition definition) {
        try {
            detail::Recorder builder{EntryKind::compute, 1, "callable"};
            detail::RecorderScope scope{builder};
            builder.set_callable(detail::callable_return_types<R>());
            _recording = builder.recording();
            record(definition, builder, std::index_sequence_for<Args...>{});
            if (auto valid = builder.finish(); !valid) _error = valid.error();
            _recording = builder.recording();
        } catch (const detail::BuildFailure &e) {
            _error = e.error();
        } catch (const ast::BuildFailure &e) {
            _error = e.error();
        } catch (const std::exception &e) {
            _error = Error{.code = ErrorCode::invalid_program,
                           .message = std::string{"Callable recording failed: "} + e.what()};
        }
    }

    [[nodiscard]] auto operator()(Argument<Args>... actual,
                                  std::source_location where = std::source_location::current()) const {
        if (_error) {
            throw detail::BuildFailure{*_error};
        }
        if (!_recording.ast) {
            throw detail::BuildFailure{Error{.code = ErrorCode::invalid_program, .message = "empty Callable",
                                             .location = SourceLocation::current(where)}};
        }
        auto &builder = detail::Recorder::current();
        std::vector<ast::CallArgument> arguments;
        arguments.reserve(sizeof...(Args));
        try {
            (actual.append(builder, arguments), ...);
        } catch (const detail::BuildFailure &failure) {
            // Report argument validation at the call rather than inside a
            // proxy helper. Errors from recording the callee stay untouched.
            auto error = failure.error();
            error.location = SourceLocation::current(where);
            throw detail::BuildFailure{std::move(error)};
        }
        auto results = builder.call(_recording, std::move(arguments), SourceLocation::current(where), _policy);
        using T = detail::native_callable_type_t<R>;
        if constexpr (std::is_void_v<T>) {
            return;
        } else {
            return detail::adopt_value<T>(builder, results[0]);
        }
    }

    template <typename... Actual>
        requires(sizeof...(Actual) == sizeof...(Args))
    [[nodiscard]] auto call_at(std::source_location where, Actual &&...actual) const {
        return (*this)(std::forward<Actual>(actual)..., where);
    }

    [[nodiscard]] const std::optional<Error> &build_error() const noexcept { return _error; }
    [[nodiscard]] const Function &recording() const noexcept { return _recording; }
    [[nodiscard]] const ast::Function &ast_function() const { return *_recording.ast; }
    [[nodiscard]] std::shared_ptr<const ast::Function> ast_ptr() const noexcept { return _recording.ast; }
    [[nodiscard]] std::string dump_ast() const {
        return _recording.ast ? ast::dump(*_recording.ast) : "<empty Callable>";
    }
};

template <typename Definition> Callable(Definition) -> Callable<detail::deduced_callable_signature_t<Definition>>;

} // namespace runes::dsl
