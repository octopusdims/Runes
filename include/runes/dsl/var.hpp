#pragma once
#include <concepts>
#include <cstdint>
#include <source_location>
#include <type_traits>
#include <utility>
#include <runes/dsl/value.hpp>

namespace runes::dsl {
template <DataType T> class Var;
namespace detail {
template <DataType T> [[nodiscard]] Var<T> adopt_var(FunctionBuilder &, ir::NodeId);
template <DataType T> struct variable_fields {
    FunctionBuilder &builder;
    ir::NodeId node;
    template <auto Member> auto get() const {
        using Field = std::remove_cvref_t<decltype(std::declval<T>().*Member)>;
        return adopt_var<Field>(builder, builder.field(node, member_index<T, Member>()));
    }
};
template <DataType T> ir::NodeId default_variable(FunctionBuilder &b, const SourceLocation &where) {
    if constexpr (AggregateType<T>)
        return b.local(ir::type_of<T>(), value_literal_node(b, T{}, where), where);
    else
        return b.local(ir::type_of<T>(), std::nullopt, where);
}
template <DataType T, typename U> ir::NodeId initialized_variable(U &&initial, const SourceLocation &where) {
    auto value = as_value<T>(std::forward<U>(initial));
    return value.builder().local(ir::type_of<T>(), value.node(), where);
}
} // namespace detail
// Noncopyable position handle. Move construction transfers the handle;
// assignment writes device state and reading it as a Value records a snapshot.
template <DataType T> class Var : public detail::named_fields<T, Var> {
    detail::FunctionBuilder *_builder{nullptr};
    ir::NodeId _node{ir::invalid_node};
    std::weak_ptr<const ir::Function> _context;
    Var(detail::FunctionBuilder &b, ir::NodeId node)
        : detail::named_fields<T, Var>{detail::variable_fields<T>{b, node}}, _builder{&b}, _node{node},
          _context{b.function_ptr()} {}
    template <DataType U> friend Var<U> detail::adopt_var(detail::FunctionBuilder &, ir::NodeId);

  public:
    using value_type = T;
    explicit Var(const std::source_location &where = std::source_location::current())
        : Var{detail::FunctionBuilder::current(),
              detail::default_variable<T>(detail::FunctionBuilder::current(), SourceLocation::current(where))} {}
    Var(const Var &) = delete;
    Var &operator=(const Var &value) {
        store(value);
        return *this;
    }
    Var(Var &&v) noexcept
        : detail::named_fields<T, Var>{static_cast<detail::named_fields<T, Var> &&>(v)},
          _builder{std::exchange(v._builder, nullptr)}, _node{std::exchange(v._node, ir::invalid_node)},
          _context{std::move(v._context)} {}
    Var &operator=(Var &&value) { return *this = static_cast<const Var &>(value); }
    template <typename U>
        requires(detail::field_initializable<T, U>() && !std::same_as<std::remove_cvref_t<U>, Var>)
    Var &operator=(U &&value) {
        store(std::forward<U>(value));
        return *this;
    }
    template <typename U>
        requires(detail::field_initializable<T, U>() && !std::same_as<std::remove_cvref_t<U>, Var>)
    Var(U &&initial, const std::source_location &where = std::source_location::current())
        : Var{detail::FunctionBuilder::current(),
              detail::initialized_variable<T>(std::forward<U>(initial), SourceLocation::current(where))} {}
    template <typename... U>
        requires(detail::aggregate_initializable<T, U...>())
    explicit Var(U &&...fields) : Var{Value<T>{std::forward<U>(fields)...}} {}
    [[nodiscard]] detail::FunctionBuilder &builder() const {
        auto *current = detail::FunctionBuilder::try_current();
        const auto context = _context.lock();
        if (!_builder || _node == ir::invalid_node || current != _builder || !context ||
            context.get() != current->function_ptr().get()) {
            throw detail::BuildFailure{
                Error{.code = ErrorCode::invalid_program,
                      .message = "variable belongs to a different or expired recording context"}};
        }
        return *current;
    }
    [[nodiscard]] ir::NodeId node() const {
        (void)builder();
        return _node;
    }
    [[nodiscard]] Value<T> load(const std::source_location &where = std::source_location::current()) const {
        return detail::materialize<T>(builder(), _node, SourceLocation::current(where));
    }
    template <typename U>
        requires(detail::field_initializable<T, U>())
    void store(U &&v, const std::source_location &where = std::source_location::current()) {
        auto value = detail::as_value<T>(std::forward<U>(v));
        auto &b = builder();
        b.assign(_node, value.node(), SourceLocation::current(where));
    }
    [[nodiscard]] auto operator[](std::size_t index) const
        requires(runes::detail::fixed_array<T>::value)
    {
        using Element = typename runes::detail::fixed_array<T>::element_type;
        auto &b = builder();
        return detail::adopt_var<Element>(b, b.field(_node, index));
    }
};

template <auto Member, RegisteredStruct T> [[nodiscard]] auto field(const Var<T> &value) {
    using Field = std::remove_cvref_t<decltype(std::declval<T>().*Member)>;
    auto &builder = value.builder();
    return detail::adopt_var<Field>(builder, builder.field(value.node(), member_index<T, Member>()));
}

namespace detail {
template <DataType T> [[nodiscard]] Var<T> adopt_var(FunctionBuilder &b, ir::NodeId node) { return Var<T>{b, node}; }
template <DataType T> struct is_var<Var<T>> : std::true_type {};
template <DataType T> struct dsl_value_type<Var<T>> {
    using type = T;
};
template <typename L, typename R, bool LeftIsValue = is_dsl_value_v<L>> struct binary_value;
template <typename L, typename R> struct binary_value<L, R, true> {
    using type = dsl_value_type_t<L>;
};
template <typename L, typename R> struct binary_value<L, R, false> {
    using type = dsl_value_type_t<R>;
};
template <typename L, typename R> using binary_value_t = typename binary_value<L, R>::type;
template <typename L, typename R>
concept BinaryOperands =
    (is_dsl_value_v<L> || is_dsl_value_v<R>) && requires { typename binary_value_t<L, R>; } &&
    DslPrimitive<binary_value_t<L, R>> && (is_dsl_value_v<L> || std::convertible_to<L, binary_value_t<L, R>>) &&
    (is_dsl_value_v<R> || std::convertible_to<R, binary_value_t<L, R>>);
template <typename L, typename R>
    requires BinaryOperands<L, R>
[[nodiscard]] auto arithmetic(ir::BinaryOp op, L &&lhs, R &&rhs) {
    using T = binary_value_t<L, R>;
    if constexpr (is_dsl_value_v<L> && is_dsl_value_v<R>)
        static_assert(std::same_as<dsl_value_type_t<L>, dsl_value_type_t<R>>, "Runes operands must have the same type");
    auto l = as_value<T>(std::forward<L>(lhs));
    auto r = as_value<T>(std::forward<R>(rhs));
    auto &builder = l.builder();
    return materialize<T>(builder, builder.binary(op, l.node(), r.node(), ir::type_of<T>()));
}
template <typename L, typename R>
    requires BinaryOperands<L, R>
[[nodiscard]] auto comparison(ir::BinaryOp op, L &&lhs, R &&rhs) {
    using T = binary_value_t<L, R>;
    static_assert(!is_vec_v<T> && !is_float_matrix_v<T>, "aggregate comparisons are not part of Runes v0.1");
    auto l = as_value<T>(std::forward<L>(lhs));
    auto r = as_value<T>(std::forward<R>(rhs));
    auto &builder = l.builder();
    return materialize<bool>(builder, builder.binary(op, l.node(), r.node(), ir::type_of<bool>()));
}
} // namespace detail
template <typename U>
    requires(!detail::is_dsl_value_v<U>)
Var(U) -> Var<std::conditional_t<std::same_as<std::remove_cvref_t<U>, int>, std::int32_t, std::remove_cvref_t<U>>>;
template <typename U>
    requires detail::is_value_v<U>
Var(U) -> Var<detail::dsl_value_type_t<U>>;
template <DataType T>
[[nodiscard]] Value<T> load(const Var<T> &v, const std::source_location &where = std::source_location::current()) {
    return v.load(where);
}
template <DataType T, typename U>
void store(Var<T> &v, U &&value, const std::source_location &where = std::source_location::current()) {
    v.store(std::forward<U>(value), where);
}
template <typename U> [[nodiscard]] auto def(U &&v) {
    if constexpr (detail::is_value_v<U>) {
        return std::remove_cvref_t<U>{std::forward<U>(v)};
    } else if constexpr (detail::is_var_v<U>) {
        return v.load();
    } else {
        using T = std::conditional_t<std::same_as<std::remove_cvref_t<U>, int>, std::int32_t, std::remove_cvref_t<U>>;
        return detail::literal_value<T>(std::forward<U>(v));
    }
}
using Bool = Value<bool>;
using Int = Value<std::int32_t>;
using UInt = Value<std::uint32_t>;
using Float = Value<float>;
using Bool2 = Value<bool2>;
using Bool3 = Value<bool3>;
using Bool4 = Value<bool4>;
using Int2 = Value<int2>;
using Int3 = Value<int3>;
using Int4 = Value<int4>;
using UInt2 = Value<uint2>;
using UInt3 = Value<uint3>;
using UInt4 = Value<uint4>;
using Float2 = Value<float2>;
using Float3 = Value<float3>;
using Float4 = Value<float4>;
} // namespace runes::dsl
