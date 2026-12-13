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
template <typename> struct is_lane : std::false_type {};
template <DataType S> struct is_lane<VarLane<S>> : std::true_type {};
template <typename T> inline constexpr bool is_lane_v = is_lane<std::remove_cvref_t<T>>::value;
template <DataType S> struct is_value<VarLane<S>> : std::true_type {};
template <DataType S> struct dsl_value_type<VarLane<S>> { using type = S; };

// The members of a vector position are scalar expressions backed by its AST
// location. A normal copy (including a copy from a temporary) is a snapshot.
// Only a move of the enclosing Var transfers the live position.
template <DataType T> struct VarComponents {
    explicit VarComponents(Recorder &, ast::ExprId) noexcept {}
};
struct TransferLane {};
template <DataType S> class VarLane final : public Value<S> {
    template <DataType> friend struct VarComponents;
    VarLane(Recorder &owner, ast::ExprId node, std::uint8_t lane) noexcept
        : Value<S>{std::in_place, NodeRef{owner.id(), node, lane, true}} {}
    VarLane(TransferLane, VarLane &other) noexcept
        : Value<S>{std::in_place, std::exchange(other._runes_ref, NodeRef{0, ast::invalid_expr})} {}

    VarLane &write(Value<S> rhs, const std::source_location &where = std::source_location::current()) {
        auto &b = this->builder();
        const auto ref = this->_runes_ref;
        const auto location = SourceLocation::current(where);
        if (!ref.position)
            throw BuildFailure{Error{.code = ErrorCode::invalid_program,
                                     .message = "cannot write a copied component snapshot, use Var for a mutable copy",
                                     .location = location}};
        // Resolve the RHS first. It may have changed the other components through
        // a mutable Callable argument, so preserve the vector after those effects.
        const auto value = rhs.node();
        const auto type = b.function().node(ref.node).type;
        const auto old = b.definition(type, ref.node, location);
        std::array<ast::ExprId, 4> lanes{ast::invalid_expr, ast::invalid_expr, ast::invalid_expr, ast::invalid_expr};
        for (unsigned i = 0; i < type.lanes; ++i)
            lanes[i] = i == ref.lane ? value : b.component(old, i, type_of<S>(), location);
        b.assign(ref.node, b.construct(type, lanes, type.lanes, location), location);
        return *this;
    }

  public:
    VarLane(const VarLane &) = default;
    VarLane &operator=(const VarLane &rhs) { return write(rhs); }
    template <typename U>
        requires(field_initializable<S, U>() && !std::same_as<std::remove_cvref_t<U>, VarLane>)
    VarLane &operator=(U &&rhs) { return write(as_value<S>(std::forward<U>(rhs))); }
};

template <typename S> struct VarComponents<Vec<S, 2>> {
    VarLane<S> x, y, r, g;
    explicit VarComponents(Recorder &owner, ast::ExprId node) noexcept
        : x{owner, node, 0}, y{owner, node, 1}, r{owner, node, 0}, g{owner, node, 1} {}
    VarComponents(VarComponents &&other) noexcept
        : x{TransferLane{}, other.x}, y{TransferLane{}, other.y}, r{TransferLane{}, other.r}, g{TransferLane{}, other.g} {}
};
template <typename S> struct VarComponents<Vec<S, 3>> : VarComponents<Vec<S, 2>> {
    VarLane<S> z, b;
    explicit VarComponents(Recorder &owner, ast::ExprId node) noexcept
        : VarComponents<Vec<S, 2>>{owner, node}, z{owner, node, 2}, b{owner, node, 2} {}
    VarComponents(VarComponents &&other) noexcept
        : VarComponents<Vec<S, 2>>{std::move(other)}, z{TransferLane{}, other.z}, b{TransferLane{}, other.b} {}
};
template <typename S> struct VarComponents<Vec<S, 4>> : VarComponents<Vec<S, 3>> {
    VarLane<S> w, a;
    explicit VarComponents(Recorder &owner, ast::ExprId node) noexcept
        : VarComponents<Vec<S, 3>>{owner, node}, w{owner, node, 3}, a{owner, node, 3} {}
    VarComponents(VarComponents &&other) noexcept
        : VarComponents<Vec<S, 3>>{std::move(other)}, w{TransferLane{}, other.w}, a{TransferLane{}, other.a} {}
};
template <DataType T> [[nodiscard]] Var<T> adopt_var(Recorder &, ast::ExprId);
template <DataType T> struct variable_fields {
    Recorder &builder;
    ast::ExprId node;
    template <auto Member> auto get() const {
        using Field = std::remove_cvref_t<decltype(std::declval<T>().*Member)>;
        return adopt_var<Field>(builder, builder.field(node, member_index<T, Member>()));
    }
};
template <DataType T> ast::ExprId default_variable(Recorder &b, const SourceLocation &where) {
    if constexpr (AggregateType<T>)
        return b.local(runes::type_of<T>(), value_literal_node(b, T{}, where), where);
    else
        return b.local(runes::type_of<T>(), std::nullopt, where);
}
template <DataType T, typename U> ast::ExprId initialized_variable(U &&initial, const SourceLocation &where) {
    auto value = as_value<T>(std::forward<U>(initial));
    return value.builder().local(runes::type_of<T>(), value.node(), where);
}
} // namespace detail
// Noncopyable position handle. Move construction transfers the handle;
// assignment writes device state and reading it as a Value records a snapshot.
template <DataType T> class Var : public detail::named_fields<T, Var>, public detail::VarComponents<T>,
                                 public detail::Swizzles<Var<T>, T> {
    detail::Recorder *_builder{nullptr};
    ast::ExprId _node{ast::invalid_expr};
    std::weak_ptr<const ast::Function> _context;
    Var(detail::Recorder &b, ast::ExprId node)
        : detail::named_fields<T, Var>{detail::variable_fields<T>{b, node}}, detail::VarComponents<T>{b, node},
          _builder{&b}, _node{node},
          _context{b.function_ptr()} {}
    template <DataType U> friend Var<U> detail::adopt_var(detail::Recorder &, ast::ExprId);

  public:
    using value_type = T;
    explicit Var(const std::source_location &where = std::source_location::current())
        : Var{detail::Recorder::current(),
              detail::default_variable<T>(detail::Recorder::current(), SourceLocation::current(where))} {}
    Var(const Var &) = delete;
    Var &operator=(const Var &value) {
        store(value);
        return *this;
    }
    Var(Var &&v) noexcept
        : detail::named_fields<T, Var>{static_cast<detail::named_fields<T, Var> &&>(v)},
          detail::VarComponents<T>{std::move(v)},
          _builder{std::exchange(v._builder, nullptr)}, _node{std::exchange(v._node, ast::invalid_expr)},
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
        : Var{detail::Recorder::current(),
              detail::initialized_variable<T>(std::forward<U>(initial), SourceLocation::current(where))} {}
    template <typename... U>
        requires(detail::aggregate_initializable<T, U...>())
    explicit Var(U &&...fields) : Var{Value<T>{std::forward<U>(fields)...}} {}
    [[nodiscard]] detail::Recorder &builder() const {
        return detail::require_recorder(_node == ast::invalid_expr ? nullptr : _builder, _context,
                                        "variable belongs to a different or expired recording context");
    }
    [[nodiscard]] ast::ExprId node() const {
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
    template <std::size_t... I>
        requires(is_vec_v<T> && sizeof...(I) >= 2u && sizeof...(I) <= 4u && ((I < is_vec<T>::size) && ...))
    [[nodiscard]] auto swizzle(const std::source_location &where = std::source_location::current()) const {
        return load(where).template swizzle<I...>(where);
    }
    [[nodiscard]] auto operator[](std::size_t index)
        requires(runes::detail::fixed_array<T>::value)
    {
        using Element = typename runes::detail::fixed_array<T>::element_type;
        auto &b = builder();
        return detail::adopt_var<Element>(b, b.field(_node, index));
    }
    [[nodiscard]] auto operator[](std::size_t index) const
        requires(runes::detail::fixed_array<T>::value)
    {
        using Element = typename runes::detail::fixed_array<T>::element_type;
        auto &b = builder();
        return detail::materialize<Element>(b, b.field(_node, index));
    }
};

template <auto Member, RegisteredStruct T> [[nodiscard]] auto field(Var<T> &value) {
    using Field = std::remove_cvref_t<decltype(std::declval<T>().*Member)>;
    auto &builder = value.builder();
    return detail::adopt_var<Field>(builder, builder.field(value.node(), member_index<T, Member>()));
}
template <auto Member, RegisteredStruct T> [[nodiscard]] auto field(Var<T> &&value) {
    return field<Member>(value);
}
template <auto Member, RegisteredStruct T> [[nodiscard]] auto field(const Var<T> &value) {
    using Field = std::remove_cvref_t<decltype(std::declval<T>().*Member)>;
    auto &builder = value.builder();
    return detail::materialize<Field>(builder, builder.field(value.node(), member_index<T, Member>()));
}

namespace detail {
template <DataType T> [[nodiscard]] Var<T> adopt_var(Recorder &b, ast::ExprId node) { return Var<T>{b, node}; }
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
[[nodiscard]] auto arithmetic(runes::BinaryOp op, L &&lhs, R &&rhs) {
    using T = binary_value_t<L, R>;
    if constexpr (is_dsl_value_v<L> && is_dsl_value_v<R>)
        static_assert(std::same_as<dsl_value_type_t<L>, dsl_value_type_t<R>>, "Runes operands must have the same type");
    auto l = as_value<T>(std::forward<L>(lhs));
    auto r = as_value<T>(std::forward<R>(rhs));
    auto &builder = l.builder();
    return materialize<T>(builder, builder.binary(op, l.node(), r.node(), runes::type_of<T>()));
}
template <typename L, typename R>
    requires BinaryOperands<L, R>
[[nodiscard]] auto comparison(runes::BinaryOp op, L &&lhs, R &&rhs) {
    using T = binary_value_t<L, R>;
    static_assert(!is_vec_v<T> && !is_float_matrix_v<T>, "aggregate comparisons are not part of Runes v0.1");
    auto l = as_value<T>(std::forward<L>(lhs));
    auto r = as_value<T>(std::forward<R>(rhs));
    auto &builder = l.builder();
    return materialize<bool>(builder, builder.binary(op, l.node(), r.node(), runes::type_of<bool>()));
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
