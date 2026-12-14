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
#include <unordered_map>

#include <runes/ast/function_builder.hpp>
#include <runes/dsl/function.hpp>

// Keep overload resolution (including requires expressions) identical across
// language modes. In C++23 the parameter names also suggest the repair.
#if defined(__cpp_deleted_function) && __cpp_deleted_function >= 202403L && \
    (__cplusplus > 202302L || (defined(_MSVC_LANG) && _MSVC_LANG > 202302L))
#define RUNES_DETAIL_DELETED(reason) = delete(reason)
#else
#define RUNES_DETAIL_DELETED(reason) = delete
#endif

namespace runes::tile {
class Builder;
}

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

// Internal recording consumes supplied construction values; callers may retain
// only const borrows. finish() ends construction and publishes a separate const AST.
class Recorder : private ast::FunctionBuilder {
    friend class runes::tile::Builder;
    std::shared_ptr<FunctionBindings> _bindings = std::make_shared<FunctionBindings>();
    std::uint64_t _id{next_id()};
    std::unordered_map<std::uint64_t, ast::ExprId> _components;
    bool _owned{};
    bool _inferred_tile_block_size{};
    std::optional<Function> _finished;
    RecordingDiagnostics _diagnostics;

    [[nodiscard]] static std::uint64_t next_id() noexcept;

  public:
    explicit Recorder(EntryKind entry = EntryKind::compute, std::uint8_t dimensions = 1,
                      std::string name = "kernel_main");
    // External construction handles remain untrusted at every API boundary.
    explicit Recorder(std::shared_ptr<ast::Function> function) : ast::FunctionBuilder{std::move(function)} {}
    Recorder(const Recorder &) = delete;
    Recorder(Recorder &&) = delete;
    Recorder &operator=(const Recorder &) = delete;
    Recorder &operator=(Recorder &&) = delete;
    [[nodiscard]] std::uint64_t id() const noexcept { return _id; }
    [[nodiscard]] const ast::Function &function() const noexcept { return ast::FunctionBuilder::function(); }
    [[nodiscard]] std::shared_ptr<const ast::Function> function_ptr() const noexcept {
        return ast::FunctionBuilder::function_ptr();
    }
    [[nodiscard]] Function recording() const { return _finished ? *_finished : Function{function_ptr(), _bindings}; }
    void add_region(RecordingRegion region) { _diagnostics.regions.push_back(std::move(region)); }
    [[nodiscard]] std::expected<void, Error> finish();
    void set_block_size(ThreadgroupSize size, SourceLocation location);
    void add_parameter(Parameter parameter) {
        ast::FunctionBuilder::function().parameters.push_back(std::move(parameter));
    }
    void set_else(ast::BlockId parent, std::size_t statement, ast::BlockId block) {
        ast::FunctionBuilder::function().block(parent).statements.at(statement).else_body = block;
    }
    using ast::FunctionBuilder::set_callable;
    using ast::FunctionBuilder::add_value_parameter;
    using ast::FunctionBuilder::add_resource_parameter;
    using ast::FunctionBuilder::return_values;
    using ast::FunctionBuilder::add_capture;
    using ast::FunctionBuilder::current_block;
    using ast::FunctionBuilder::append_node;
    using ast::FunctionBuilder::append_statement;
    using ast::FunctionBuilder::create_block;
    using ast::FunctionBuilder::push_block;
    using ast::FunctionBuilder::pop_block;
    using ast::FunctionBuilder::literal;
    using ast::FunctionBuilder::local;
    using ast::FunctionBuilder::definition;
    using ast::FunctionBuilder::unary;
    using ast::FunctionBuilder::binary;
    using ast::FunctionBuilder::cast;
    using ast::FunctionBuilder::intrinsic;
    using ast::FunctionBuilder::bitcast;
    using ast::FunctionBuilder::trace;
    using ast::FunctionBuilder::trace_result;
    using ast::FunctionBuilder::construct;
    using ast::FunctionBuilder::extract;
    // Cache only pure projections of immutable snapshots, never block-local definitions.
    [[nodiscard]] ast::ExprId component(ast::ExprId vector, unsigned lane, Type type, SourceLocation location = {}) {
        auto [it, added] = _components.try_emplace((std::uint64_t{vector} << 2u) | lane);
        if (added) it->second = extract(vector, lane, type, std::move(location));
        return it->second;
    }
    using ast::FunctionBuilder::field;
    using ast::FunctionBuilder::insert_field;
    using ast::FunctionBuilder::builtin;
    using ast::FunctionBuilder::stage_input;
    using ast::FunctionBuilder::buffer_size;
    using ast::FunctionBuilder::buffer_read;
    using ast::FunctionBuilder::uniform_read;
    using ast::FunctionBuilder::buffer_write;
    using ast::FunctionBuilder::atomic_fetch_add;
    using ast::FunctionBuilder::texture_size;
    using ast::FunctionBuilder::texture_read;
    using ast::FunctionBuilder::texture_sample_level;
    using ast::FunctionBuilder::texture_write;
    using ast::FunctionBuilder::add_private;
    using ast::FunctionBuilder::private_read;
    using ast::FunctionBuilder::private_write;
    using ast::FunctionBuilder::set_position;
    using ast::FunctionBuilder::set_varying;
    using ast::FunctionBuilder::set_color;
    using ast::FunctionBuilder::add_shared;
    using ast::FunctionBuilder::shared_read;
    using ast::FunctionBuilder::shared_write;
    using ast::FunctionBuilder::assign;
    using ast::FunctionBuilder::barrier;
    using ast::FunctionBuilder::break_;
    using ast::FunctionBuilder::continue_;
    using ast::FunctionBuilder::return_;

    [[nodiscard]] std::vector<ast::ExprId> call(const Function &callee, std::vector<ast::CallArgument> arguments,
                                                SourceLocation location = {}, std::optional<CallPolicy> policy = {});
    [[nodiscard]] std::uint32_t capture_resource(ParameterKind kind, Type type, ResourceAccess access,
                                                 ResourceLease resource, SourceLocation location = {},
                                                 std::uint32_t texture_count = 0);
    [[nodiscard]] static Recorder &current();
    [[nodiscard]] static Recorder *try_current() noexcept;
    static void set_current(Recorder *builder) noexcept;
};

struct NodeRef {
    std::uint64_t recording_id;
    ast::ExprId node;
    std::uint8_t lane{4}; // A value in its own right, or a pending scalar projection (0..3).
    bool position{};      // A writable lane of a local vector until copied as a snapshot.
};

[[nodiscard]] inline Recorder &require_recorder(NodeRef ref, const char *message,
                                                const std::source_location &where = std::source_location::current()) {
    auto *current = Recorder::try_current();
    if (!current || current->id() != ref.recording_id || ref.node == ast::invalid_expr)
        throw BuildFailure{Error{.code = ErrorCode::invalid_program, .message = message,
                                 .location = SourceLocation::current(where)}};
    return *current;
}

[[nodiscard]] inline Recorder &require_recorder(Recorder *owner, const std::weak_ptr<const ast::Function> &recording,
                                                const char *message,
                                                const std::source_location &where = std::source_location::current()) {
    auto *current = Recorder::try_current();
    const auto context = recording.lock();
    if (!current || current != owner || !context || context.get() != &current->function())
        throw BuildFailure{Error{.code = ErrorCode::invalid_program, .message = message,
                                 .location = SourceLocation::current(where)}};
    return *current;
}

class RecorderScope {
  private:
    Recorder *_previous;

  public:
    explicit RecorderScope(Recorder &builder) noexcept;
    ~RecorderScope();
    RecorderScope(const RecorderScope &) = delete;
    RecorderScope &operator=(const RecorderScope &) = delete;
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
