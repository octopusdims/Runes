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

#include <runes/ir.hpp>
#include <runes/ir/recorded_function.hpp>

namespace runes::dsl {

namespace detail {

class BuildFailure final : public std::exception {
private:
    Error _error;
    std::string _description;

public:
    explicit BuildFailure(Error error)
        : _error{std::move(error)}, _description{_error.describe()} {}

    [[nodiscard]] const char *what() const noexcept override { return _description.c_str(); }
    [[nodiscard]] const Error &error() const noexcept { return _error; }
};

class FunctionBuilder {
private:
    std::shared_ptr<ir::Function> _function;
    std::shared_ptr<ir::RecordedFunction> _recorded;
    std::vector<ir::BlockId> _block_stack;

public:
    explicit FunctionBuilder(std::shared_ptr<ir::Function> function);

    [[nodiscard]] ir::Function &function() noexcept { return *_function; }
    [[nodiscard]] const ir::Function &function() const noexcept { return *_function; }
    [[nodiscard]] std::shared_ptr<ir::Function> function_ptr() const noexcept { return _function; }
    [[nodiscard]] std::shared_ptr<ir::RecordedFunction> recorded_function() const noexcept { return _recorded; }
    void set_callable(std::vector<ir::Type> returns);
    [[nodiscard]] ir::NodeId add_value_parameter(ir::Type type, bool reference,
                                                SourceLocation location = {});
    void add_resource_parameter(std::uint32_t parameter);
    [[nodiscard]] std::vector<ir::NodeId> call(
        std::shared_ptr<const ir::RecordedFunction> callee,
        std::vector<ir::CallArgument> arguments, SourceLocation location = {});
    void return_values(std::vector<ir::NodeId> values, SourceLocation location = {});
    [[nodiscard]] std::uint32_t capture_resource(
        ir::ParameterKind kind, ir::Type type, ir::Access access,
        std::shared_ptr<runes::detail::ResourceState> resource, std::uint64_t device_id,
        SourceLocation location = {});
    [[nodiscard]] ir::BlockId current_block() const;

    [[nodiscard]] ir::NodeId append_node(ir::Node node);
    void append_statement(ir::Statement statement);
    [[nodiscard]] ir::BlockId create_block();
    void push_block(ir::BlockId block);
    void pop_block();

    [[nodiscard]] ir::NodeId literal(ir::Type type,
                                     std::array<std::uint32_t, 4> words,
                                     SourceLocation location = {});
    [[nodiscard]] ir::NodeId local(ir::Type type,
                                   std::optional<ir::NodeId> initial,
                                   SourceLocation location);
    [[nodiscard]] ir::NodeId definition(ir::Type type, ir::NodeId initial,
                                        SourceLocation location = {});
    [[nodiscard]] ir::NodeId unary(ir::UnaryOp op, ir::NodeId value, ir::Type type,
                                   SourceLocation location = {});
    [[nodiscard]] ir::NodeId binary(ir::BinaryOp op, ir::NodeId lhs, ir::NodeId rhs,
                                    ir::Type type, SourceLocation location = {});
    [[nodiscard]] ir::NodeId cast(ir::NodeId value, ir::Type type,
                                  SourceLocation location = {});
    [[nodiscard]] ir::NodeId intrinsic(ir::IntrinsicOp op, std::array<ir::NodeId, 4> operands,
                                      ir::Type type, SourceLocation location = {});
    [[nodiscard]] ir::NodeId bitcast(ir::NodeId value, ir::Type type,
                                     SourceLocation location = {});
    [[nodiscard]] ir::NodeId trace(std::uint32_t parameter, ir::NodeId origin_tmin,
                                   ir::NodeId direction_tmax, ir::NodeId mask, bool closest,
                                   SourceLocation location = {});
    [[nodiscard]] ir::NodeId trace_result(ir::NodeId trace, ir::TraceResultKind field,
                                          SourceLocation location = {});
    [[nodiscard]] ir::NodeId construct(ir::Type type,
                                       std::array<ir::NodeId, 4> components,
                                       std::uint32_t count,
                                       SourceLocation location = {});
    [[nodiscard]] ir::NodeId extract(ir::NodeId vector, std::uint32_t component,
                                     ir::Type type, SourceLocation location = {});
    [[nodiscard]] ir::NodeId builtin(ir::NodeKind kind, std::uint32_t component,
                                     SourceLocation location = {});
    [[nodiscard]] ir::NodeId stage_input(std::uint32_t location, ir::Type type,
                                         SourceLocation source_location);
    [[nodiscard]] ir::NodeId buffer_size(std::uint32_t parameter,
                                         SourceLocation location);
    [[nodiscard]] ir::NodeId buffer_read(std::uint32_t parameter, ir::NodeId index,
                                         ir::Type type, SourceLocation location);
    [[nodiscard]] ir::NodeId uniform_read(std::uint32_t parameter, ir::Type type,
                                          SourceLocation location);
    void buffer_write(std::uint32_t parameter, ir::NodeId index, ir::NodeId value,
                      SourceLocation location);
    [[nodiscard]] ir::NodeId atomic_fetch_add(std::uint32_t parameter,
                                              ir::NodeId index, ir::NodeId value,
                                              ir::Type type, SourceLocation location);
    [[nodiscard]] ir::NodeId texture_size(std::uint32_t parameter,
                                          std::uint32_t component,
                                          SourceLocation location);
    [[nodiscard]] ir::NodeId texture_read(std::uint32_t parameter,
                                          ir::NodeId coordinate, ir::Type type,
                                          SourceLocation location);
    [[nodiscard]] ir::NodeId texture_sample_level(std::uint32_t texture_parameter,
                                                  std::uint32_t sampler_parameter,
                                                  ir::NodeId uv, ir::NodeId lod,
                                                  ir::Type type,
                                                  SourceLocation location);
    void texture_write(std::uint32_t parameter, ir::NodeId coordinate,
                       ir::NodeId value, SourceLocation location);
    [[nodiscard]] std::uint32_t add_private(ir::Type type, std::uint32_t count,
                                            std::string name);
    [[nodiscard]] ir::NodeId private_read(std::uint32_t allocation,
                                          ir::NodeId index, ir::Type type,
                                          SourceLocation location);
    void private_write(std::uint32_t allocation, ir::NodeId index,
                       ir::NodeId value, SourceLocation location);
    void set_position(ir::NodeId value, SourceLocation location);
    void set_varying(std::uint32_t location, ir::NodeId value,
                     SourceLocation source_location);
    void set_color(std::uint32_t attachment, ir::NodeId value,
                   SourceLocation source_location);
    [[nodiscard]] std::uint32_t add_shared(ir::Type type, std::uint32_t count,
                                           std::string name);
    [[nodiscard]] ir::NodeId shared_read(std::uint32_t allocation, ir::NodeId index,
                                         ir::Type type, SourceLocation location);
    void shared_write(std::uint32_t allocation, ir::NodeId index, ir::NodeId value,
                      SourceLocation location);

    void assign(ir::NodeId local, ir::NodeId value, SourceLocation location);
    void barrier(SourceLocation location);
    void break_(SourceLocation location);
    void continue_(SourceLocation location);
    void return_(std::optional<ir::NodeId> value, SourceLocation location);

    [[nodiscard]] static FunctionBuilder &current();
    [[nodiscard]] static FunctionBuilder *try_current() noexcept;
    static void set_current(FunctionBuilder *builder) noexcept;
};

class BuilderScope {
private:
    FunctionBuilder *_previous;

public:
    explicit BuilderScope(FunctionBuilder &builder) noexcept;
    ~BuilderScope();
    BuilderScope(const BuilderScope &) = delete;
    BuilderScope &operator=(const BuilderScope &) = delete;
};

template<typename T>
[[nodiscard]] std::array<std::uint32_t, 4> literal_words(const T &value) {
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

template<typename>
struct is_value : std::false_type {};
template<typename>
struct is_var : std::false_type {};

template<typename T>
inline constexpr bool is_value_v = is_value<std::remove_cvref_t<T>>::value;
template<typename T>
inline constexpr bool is_var_v = is_var<std::remove_cvref_t<T>>::value;
template<typename T>
inline constexpr bool is_dsl_value_v = is_value_v<T> || is_var_v<T>;

template<typename T>
struct dsl_value_type;

template<typename T>
using dsl_value_type_t = typename dsl_value_type<std::remove_cvref_t<T>>::type;

template<typename F>
struct function_traits : function_traits<decltype(&std::remove_reference_t<F>::operator())> {};

template<typename R, typename... Args>
struct function_traits<R (*)(Args...)> {
    using return_type = R;
    using args_tuple = std::tuple<std::remove_cvref_t<Args>...>;
    using declared_args_tuple = std::tuple<Args...>;
    static constexpr std::size_t arity = sizeof...(Args);
};

template<typename R, typename... Args>
struct function_traits<R (*)(Args...) noexcept> : function_traits<R (*)(Args...)> {};

template<typename C, typename R, typename... Args>
struct function_traits<R (C::*)(Args...) const> {
    using return_type = R;
    using args_tuple = std::tuple<std::remove_cvref_t<Args>...>;
    using declared_args_tuple = std::tuple<Args...>;
    static constexpr std::size_t arity = sizeof...(Args);
};

template<typename C, typename R, typename... Args>
struct function_traits<R (C::*)(Args...)> : function_traits<R (C::*)(Args...) const> {};

template<typename C, typename R, typename... Args>
struct function_traits<R (C::*)(Args...) const noexcept>
    : function_traits<R (C::*)(Args...) const> {};

template<typename C, typename R, typename... Args>
struct function_traits<R (C::*)(Args...) noexcept>
    : function_traits<R (C::*)(Args...) const> {};

} // namespace detail

} // namespace runes::dsl
