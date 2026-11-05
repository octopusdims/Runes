#pragma once

#include <array>
#include <bit>
#include <concepts>
#include <cstdint>
#include <exception>
#include <functional>
#include <memory>
#include <optional>
#include <source_location>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>

#include <runes/ast/builder.hpp>
#include <runes/dsl/recording.hpp>

namespace runes::dsl {

namespace detail {

class BuildFailure final : public std::exception {
  private:
    Error _error;
    std::string _description;

  public:
    explicit BuildFailure(Error error) : _error{std::move(error)}, _description{_error.describe()} {}

    [[nodiscard]] const char *what() const noexcept override { return _description.c_str(); }
    [[nodiscard]] const Error &error() const noexcept { return _error; }
};

class RecordingContext : public ast::FunctionBuilder {
    std::shared_ptr<CaptureBindings> _bindings = std::make_shared<CaptureBindings>();

  public:
    explicit RecordingContext(std::shared_ptr<ast::Function> function) : ast::FunctionBuilder{std::move(function)} {}
    [[nodiscard]] Recording recording() const { return {function_ptr(), _bindings}; }
    [[nodiscard]] std::vector<ast::NodeId> call(const Recording &callee, std::vector<ast::CallArgument> arguments,
                                                SourceLocation location = {});
    [[nodiscard]] std::uint32_t capture_resource(ParameterKind kind, Type type, ResourceAccess access,
                                                 ResourceLease resource, SourceLocation location = {});
    [[nodiscard]] static RecordingContext &current();
    [[nodiscard]] static RecordingContext *try_current() noexcept;
    static void set_current(RecordingContext *builder) noexcept;
};

[[nodiscard]] inline RecordingContext &require_recording_context(RecordingContext *owner,
                                                                 const std::weak_ptr<const ast::Function> &recording,
                                                                 const char *message) {
    auto *current = RecordingContext::try_current();
    const auto context = recording.lock();
    if (!current || current != owner || !context || context.get() != &current->function())
        throw BuildFailure{Error{.code = ErrorCode::invalid_program, .message = message}};
    return *current;
}

class BuilderScope {
  private:
    RecordingContext *_previous;

  public:
    explicit BuilderScope(RecordingContext &builder) noexcept;
    ~BuilderScope();
    BuilderScope(const BuilderScope &) = delete;
    BuilderScope &operator=(const BuilderScope &) = delete;
};

template <typename T> [[nodiscard]] std::array<std::uint32_t, 4> literal_words(const T &value) {
    using U = std::remove_cv_t<T>;
    std::array<std::uint32_t, 4> words{};
    if constexpr (std::same_as<U, bool>) {
        words[0] = value ? 1u : 0u;
    } else if constexpr (std::same_as<U, std::int32_t>) {
        words[0] = std::bit_cast<std::uint32_t>(value);
    } else if constexpr (std::same_as<U, std::uint32_t>) {
        words[0] = value;
    } else if constexpr (std::same_as<U, float>) {
        words[0] = std::bit_cast<std::uint32_t>(value);
    } else if constexpr (is_vec_v<U>) {
        for (std::size_t i = 0; i < is_vec<U>::size; ++i) {
            words[i] = literal_words(value.data[i])[0];
        }
    } else {
        static_assert(std::is_void_v<U>, "unsupported Runes literal");
    }
    return words;
}

template <typename> struct is_value : std::false_type {};
template <typename> struct is_var : std::false_type {};

template <typename T> inline constexpr bool is_value_v = is_value<std::remove_cvref_t<T>>::value;
template <typename T> inline constexpr bool is_var_v = is_var<std::remove_cvref_t<T>>::value;
template <typename T> inline constexpr bool is_dsl_value_v = is_value_v<T> || is_var_v<T>;

template <typename T> struct dsl_value_type;

template <typename T> using dsl_value_type_t = typename dsl_value_type<std::remove_cvref_t<T>>::type;

template <typename F> struct function_traits : function_traits<decltype(&std::remove_reference_t<F>::operator())> {};

template <typename R, typename... Args> struct function_traits<R (*)(Args...)> {
    using return_type = R;
    using args_tuple = std::tuple<std::remove_cvref_t<Args>...>;
    using declared_args_tuple = std::tuple<Args...>;
    static constexpr std::size_t arity = sizeof...(Args);
};

template <typename R, typename... Args>
struct function_traits<R (*)(Args...) noexcept> : function_traits<R (*)(Args...)> {};

template <typename C, typename R, typename... Args>
struct function_traits<R (C::*)(Args...) const> : function_traits<R (*)(Args...)> {};

template <typename C, typename R, typename... Args>
struct function_traits<R (C::*)(Args...)> : function_traits<R (C::*)(Args...) const> {};

template <typename C, typename R, typename... Args>
struct function_traits<R (C::*)(Args...) const noexcept> : function_traits<R (C::*)(Args...) const> {};

template <typename C, typename R, typename... Args>
struct function_traits<R (C::*)(Args...) noexcept> : function_traits<R (C::*)(Args...) const> {};

} // namespace detail

} // namespace runes::dsl
