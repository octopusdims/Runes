#pragma once

#include <array>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <source_location>
#include <type_traits>
#include <utility>

#include <runes/dsl/var.hpp>

namespace runes::dsl {

namespace detail {
template <typename X>
using operand_t = typename std::conditional_t<is_dsl_value_v<X>, dsl_value_type<std::remove_cvref_t<X>>,
                                              std::type_identity<std::remove_cvref_t<X>>>::type;

// Only arithmetic and componentwise bounds broadcast. Bit operations, dot,
// cross, assignment and resource binding keep their exact shape contracts.
template <typename S, typename V>
concept ScalarForVector = is_vec_v<operand_t<V>> && !std::same_as<operand_t<S>, bool> &&
                          std::same_as<operand_t<S>, typename is_vec<operand_t<V>>::scalar_type>;

template <typename L, typename R>
concept ArithmeticOperands =
    (BinaryOperands<L, R> &&
     (!is_dsl_value_v<L> || !is_dsl_value_v<R> || std::same_as<operand_t<L>, operand_t<R>>)) ||
    ((is_dsl_value_v<L> || is_dsl_value_v<R>) && (ScalarForVector<L, R> || ScalarForVector<R, L>));

template <typename L, typename R>
using arithmetic_type_t = std::conditional_t<is_vec_v<operand_t<L>>, operand_t<L>,
                          std::conditional_t<is_vec_v<operand_t<R>>, operand_t<R>, binary_value_t<L, R>>>;

template <typename T, typename X>
[[nodiscard]] Value<T> arithmetic_operand(X &&v) {
    if constexpr (ScalarForVector<X, T>)
        return Value<T>{std::forward<X>(v)};
    else
        return as_value<T>(std::forward<X>(v));
}

template <runes::BinaryOp Op, typename L, typename R>
[[nodiscard]] auto arithmetic_expression(L &&lhs, R &&rhs) {
    using T = arithmetic_type_t<L, R>;
    static_assert(!runes::type_of<T>().is_bool(), "Runes arithmetic operators do not accept bool values");
    static_assert(Op != runes::BinaryOp::divide || !is_float_matrix_v<T>,
                  "Runes does not define matrix division");
    if constexpr (ScalarForVector<L, R> || ScalarForVector<R, L>) {
        auto a = arithmetic_operand<T>(std::forward<L>(lhs));
        auto b = arithmetic_operand<T>(std::forward<R>(rhs));
        return arithmetic(Op, a, b);
    } else {
        return arithmetic(Op, std::forward<L>(lhs), std::forward<R>(rhs));
    }
}
} // namespace detail

template <typename L, typename R>
    requires detail::ArithmeticOperands<L, R>
[[nodiscard]] auto operator+(L &&lhs, R &&rhs) {
    return detail::arithmetic_expression<runes::BinaryOp::add>(std::forward<L>(lhs), std::forward<R>(rhs));
}
template <typename L, typename R>
    requires detail::ArithmeticOperands<L, R>
[[nodiscard]] auto operator-(L &&lhs, R &&rhs) {
    return detail::arithmetic_expression<runes::BinaryOp::subtract>(std::forward<L>(lhs), std::forward<R>(rhs));
}
template <typename L, typename R>
    requires detail::ArithmeticOperands<L, R>
[[nodiscard]] auto operator*(L &&lhs, R &&rhs) {
    return detail::arithmetic_expression<runes::BinaryOp::multiply>(std::forward<L>(lhs), std::forward<R>(rhs));
}
template <typename L, typename R>
    requires detail::ArithmeticOperands<L, R>
[[nodiscard]] auto operator/(L &&lhs, R &&rhs) {
    return detail::arithmetic_expression<runes::BinaryOp::divide>(std::forward<L>(lhs), std::forward<R>(rhs));
}
template <typename L, typename R>
    requires detail::BinaryOperands<L, R>
[[nodiscard]] auto operator%(L &&lhs, R &&rhs) {
    using T = detail::binary_value_t<L, R>;
    static_assert(std::same_as<T, std::int32_t> || std::same_as<T, std::uint32_t>,
                  "Runes modulo requires an integer type");
    return detail::arithmetic(runes::BinaryOp::modulo, std::forward<L>(lhs), std::forward<R>(rhs));
}

template <typename L, typename R>
    requires detail::BinaryOperands<L, R>
[[nodiscard]] auto operator&(L &&lhs, R &&rhs) {
    using T = detail::binary_value_t<L, R>;
    static_assert(std::same_as<T, bool> || std::same_as<T, std::int32_t> || std::same_as<T, std::uint32_t>,
                  "Runes bitwise operations require an integer or scalar bool type");
    constexpr auto operation = std::same_as<T, bool> ? runes::BinaryOp::logical_and : runes::BinaryOp::bit_and;
    return detail::arithmetic(operation, std::forward<L>(lhs), std::forward<R>(rhs));
}
template <typename L, typename R>
    requires detail::BinaryOperands<L, R>
[[nodiscard]] auto operator|(L &&lhs, R &&rhs) {
    using T = detail::binary_value_t<L, R>;
    static_assert(std::same_as<T, bool> || std::same_as<T, std::int32_t> || std::same_as<T, std::uint32_t>,
                  "Runes bitwise operations require an integer or scalar bool type");
    constexpr auto operation = std::same_as<T, bool> ? runes::BinaryOp::logical_or : runes::BinaryOp::bit_or;
    return detail::arithmetic(operation, std::forward<L>(lhs), std::forward<R>(rhs));
}
template <typename L, typename R>
    requires detail::BinaryOperands<L, R>
[[nodiscard]] auto operator^(L &&lhs, R &&rhs) {
    using T = detail::binary_value_t<L, R>;
    static_assert(std::same_as<T, std::int32_t> || std::same_as<T, std::uint32_t>,
                  "Runes bitwise operations require an integer type");
    return detail::arithmetic(runes::BinaryOp::bit_xor, std::forward<L>(lhs), std::forward<R>(rhs));
}

// Shift counts are reduced modulo 32 on every backend, including the interpreter.
template <typename L, typename R>
    requires detail::BinaryOperands<L, R> && std::same_as<detail::binary_value_t<L, R>, std::uint32_t>
[[nodiscard]] auto operator<<(L &&lhs, R &&rhs) {
    return detail::arithmetic(runes::BinaryOp::shift_left, std::forward<L>(lhs), std::forward<R>(rhs));
}

template <typename L, typename R>
    requires detail::BinaryOperands<L, R> && std::same_as<detail::binary_value_t<L, R>, std::uint32_t>
[[nodiscard]] auto operator>>(L &&lhs, R &&rhs) {
    return detail::arithmetic(runes::BinaryOp::shift_right, std::forward<L>(lhs), std::forward<R>(rhs));
}

namespace detail {
template <typename L, typename R>
concept CompoundOperands =
    (is_var_v<L> || is_lane_v<L>) && !std::is_const_v<std::remove_reference_t<L>> &&
    ((BinaryOperands<L, R> && field_initializable<dsl_value_type_t<L>, R>()) || ScalarForVector<R, L>);

template <typename L>
concept IntegerVariable =
    std::same_as<dsl_value_type_t<L>, std::int32_t> || std::same_as<dsl_value_type_t<L>, std::uint32_t>;
} // namespace detail

// Reuse ordinary operators and value assignment: read both operands before
// writing the position. Forwarding the left handle also admits array elements.
#define RUNES_DETAIL_COMPOUND_ASSIGN(Assignment, Operation, ...)                                                       \
    template <typename L, typename R>                                                                                  \
        requires detail::CompoundOperands<L, R> && (__VA_ARGS__)                                                       \
    decltype(auto) operator Assignment(L &&lhs, R &&rhs) {                                                             \
        lhs = lhs Operation std::forward<R>(rhs);                                                                      \
        if constexpr (std::is_lvalue_reference_v<L>)                                                                   \
            return static_cast<std::remove_reference_t<L> &>(lhs);                                                     \
        else                                                                                                           \
            return std::remove_reference_t<L>{std::move(lhs)};                                                         \
    }

RUNES_DETAIL_COMPOUND_ASSIGN(+=, +, !runes::type_of<detail::dsl_value_type_t<L>>().is_bool())
RUNES_DETAIL_COMPOUND_ASSIGN(-=, -, !runes::type_of<detail::dsl_value_type_t<L>>().is_bool())
RUNES_DETAIL_COMPOUND_ASSIGN(*=, *, !runes::type_of<detail::dsl_value_type_t<L>>().is_bool())
RUNES_DETAIL_COMPOUND_ASSIGN(/=, /,
                             !runes::type_of<detail::dsl_value_type_t<L>>().is_bool() &&
                                 !is_float_matrix_v<detail::dsl_value_type_t<L>>)
RUNES_DETAIL_COMPOUND_ASSIGN(%=, %, detail::IntegerVariable<L>)
RUNES_DETAIL_COMPOUND_ASSIGN(&=, &, detail::IntegerVariable<L> || std::same_as<detail::dsl_value_type_t<L>, bool>)
RUNES_DETAIL_COMPOUND_ASSIGN(|=, |, detail::IntegerVariable<L> || std::same_as<detail::dsl_value_type_t<L>, bool>)
RUNES_DETAIL_COMPOUND_ASSIGN(^=, ^, detail::IntegerVariable<L>)
RUNES_DETAIL_COMPOUND_ASSIGN(<<=, <<, std::same_as<detail::dsl_value_type_t<L>, std::uint32_t>)
RUNES_DETAIL_COMPOUND_ASSIGN(>>=, >>, std::same_as<detail::dsl_value_type_t<L>, std::uint32_t>)
#undef RUNES_DETAIL_COMPOUND_ASSIGN

[[nodiscard]] inline Value<bool> logical_and(const Value<bool> &lhs, const Value<bool> &rhs) {
    return detail::arithmetic(runes::BinaryOp::logical_and, lhs, rhs);
}
[[nodiscard]] inline Value<bool> logical_or(const Value<bool> &lhs, const Value<bool> &rhs) {
    return detail::arithmetic(runes::BinaryOp::logical_or, lhs, rhs);
}
bool operator&&(const Value<bool> &use_all_or_if_value, const Value<bool> &)
    RUNES_DETAIL_DELETED("Use all(a, b) for safe conditions or if_value / nested if_ to guard the second operand.");
bool operator||(const Value<bool> &use_any_or_if_value, const Value<bool> &)
    RUNES_DETAIL_DELETED("Use any(a, b) for safe conditions or if_value / nested if_ to guard the second operand.");

namespace detail {
template <typename S, typename V>
concept ComparisonBroadcast = is_vec_v<operand_t<V>> &&
                              std::same_as<operand_t<S>, typename is_vec<operand_t<V>>::scalar_type>;
template <typename L, typename R>
concept Comparable =
    (is_dsl_value_v<L> || is_dsl_value_v<R>) &&
    (ComparisonBroadcast<L, R> || ComparisonBroadcast<R, L> ||
     (BinaryOperands<L, R> && !is_float_matrix_v<binary_value_t<L, R>> &&
      (!is_dsl_value_v<L> || !is_dsl_value_v<R> || std::same_as<operand_t<L>, operand_t<R>>)));
template <typename L, typename R>
concept OrderedComparable = Comparable<L, R> && (!type_of<arithmetic_type_t<L, R>>().is_bool());

template <typename L, typename R>
[[nodiscard]] auto compare(BinaryOp op, L &&lhs, R &&rhs) {
    using T = arithmetic_type_t<L, R>;
    if constexpr (!is_vec_v<T>) {
        return comparison(op, std::forward<L>(lhs), std::forward<R>(rhs));
    } else {
        // The IR compares scalars. Snapshot each input once and reuse its
        // scalar node for a broadcast, including a mutable vector component.
        const auto a = as_value<operand_t<L>>(std::forward<L>(lhs));
        const auto b = as_value<operand_t<R>>(std::forward<R>(rhs));
        auto &builder = a.builder();
        const auto x = a.node(), y = b.node();
        const auto scalar = type_of<typename is_vec<T>::scalar_type>();
        constexpr auto width = is_vec<T>::size;
        using Mask = BoolVec<width>;
        std::array<ast::ExprId, 4> mask{ast::invalid_expr, ast::invalid_expr, ast::invalid_expr, ast::invalid_expr};
        for (unsigned i = 0; i < width; ++i) {
            const auto l = is_vec_v<operand_t<L>> ? builder.component(x, i, scalar) : x;
            const auto r = is_vec_v<operand_t<R>> ? builder.component(y, i, scalar) : y;
            mask[i] = builder.binary(op, l, r, type_of<bool>());
        }
        return materialize<Mask>(builder, builder.construct(type_of<Mask>(), mask, width));
    }
}
} // namespace detail

template <typename L, typename R>
    requires detail::Comparable<L, R>
[[nodiscard]] auto operator==(L &&lhs, R &&rhs) {
    return detail::compare(runes::BinaryOp::equal, std::forward<L>(lhs), std::forward<R>(rhs));
}
template <typename L, typename R>
    requires detail::Comparable<L, R>
[[nodiscard]] auto operator!=(L &&lhs, R &&rhs) {
    return detail::compare(runes::BinaryOp::not_equal, std::forward<L>(lhs), std::forward<R>(rhs));
}
template <typename L, typename R>
    requires detail::OrderedComparable<L, R>
[[nodiscard]] auto operator<(L &&lhs, R &&rhs) {
    return detail::compare(runes::BinaryOp::less, std::forward<L>(lhs), std::forward<R>(rhs));
}
template <typename L, typename R>
    requires detail::OrderedComparable<L, R>
[[nodiscard]] auto operator<=(L &&lhs, R &&rhs) {
    return detail::compare(runes::BinaryOp::less_equal, std::forward<L>(lhs), std::forward<R>(rhs));
}
template <typename L, typename R>
    requires detail::OrderedComparable<L, R>
[[nodiscard]] auto operator>(L &&lhs, R &&rhs) {
    return detail::compare(runes::BinaryOp::greater, std::forward<L>(lhs), std::forward<R>(rhs));
}
template <typename L, typename R>
    requires detail::OrderedComparable<L, R>
[[nodiscard]] auto operator>=(L &&lhs, R &&rhs) {
    return detail::compare(runes::BinaryOp::greater_equal, std::forward<L>(lhs), std::forward<R>(rhs));
}

template <DslPrimitive T> [[nodiscard]] Value<T> operator-(const Value<T> &value) {
    static_assert(runes::type_of<T>().scalar != runes::ScalarKind::bool_,
                  "Runes arithmetic operators do not accept bool values");
    auto &builder = value.builder();
    return detail::materialize<T>(builder, builder.unary(runes::UnaryOp::negate, value.node(), runes::type_of<T>()));
}

template <typename T>
    requires(std::same_as<T, std::int32_t> || std::same_as<T, std::uint32_t>)
[[nodiscard]] Value<T> operator~(const Value<T> &value) {
    auto &builder = value.builder();
    return detail::materialize<T>(builder, builder.unary(runes::UnaryOp::bit_not, value.node(), runes::type_of<T>()));
}

template <DslPrimitive T> [[nodiscard]] Value<T> operator-(const Var<T> &value) { return -value.load(); }
template <typename T>
    requires(std::same_as<T, std::int32_t> || std::same_as<T, std::uint32_t>)
[[nodiscard]] Value<T> operator~(const Var<T> &value) {
    return ~value.load();
}

template <DslPrimitive To, typename From>
    requires(detail::is_dsl_value_v<From> && DslPrimitive<detail::dsl_value_type_t<From>>)
[[nodiscard]] Value<To> cast(From &&value, const std::source_location &where = std::source_location::current()) {
    using Source = detail::dsl_value_type_t<From>;
    constexpr auto source_type = runes::type_of<Source>();
    constexpr auto target_type = runes::type_of<To>();
    static_assert(source_type.lanes == target_type.lanes && source_type.columns == target_type.columns,
                  "Runes casts preserve vector and matrix shape");
    static_assert(!source_type.is_matrix() && !target_type.is_matrix(),
                  "matrix element casts are deferred beyond v0.1");
    auto expression = detail::as_value<Source>(std::forward<From>(value));
    auto &builder = expression.builder();
    const auto location = SourceLocation::current(where);
    return detail::materialize<To>(builder, builder.cast(expression.node(), target_type, location), location);
}

template <DslPrimitive To, typename From>
    requires detail::is_dsl_value_v<From> && DslPrimitive<detail::dsl_value_type_t<From>> &&
             (!runes::type_of<To>().is_bool()) && (!runes::type_of<To>().is_matrix()) &&
             (!runes::type_of<detail::dsl_value_type_t<From>>().is_bool()) &&
             (!runes::type_of<detail::dsl_value_type_t<From>>().is_matrix()) &&
             (runes::type_of<To>().lanes == runes::type_of<detail::dsl_value_type_t<From>>().lanes)
[[nodiscard]] Value<To> bitcast(From &&value, const std::source_location &where = std::source_location::current()) {
    using Source = detail::dsl_value_type_t<From>;
    auto expression = detail::as_value<Source>(std::forward<From>(value));
    const auto location = SourceLocation::current(where);
    auto &builder = expression.builder();
    return detail::materialize<To>(builder, builder.bitcast(expression.node(), runes::type_of<To>(), location),
                                   location);
}

[[nodiscard]] inline Value<bool> operator!(const Value<bool> &value) {
    auto &builder = value.builder();
    return detail::materialize<bool>(builder,
                                     builder.unary(runes::UnaryOp::logical_not, value.node(), runes::type_of<bool>()));
}

namespace detail {
template <typename T>
concept Predicate = is_dsl_value_v<T> && std::same_as<dsl_value_type_t<T>, bool>;

template <typename T>
concept BooleanVector = is_dsl_value_v<T> && is_vec_v<dsl_value_type_t<T>> &&
                        std::same_as<typename is_vec<dsl_value_type_t<T>>::scalar_type, bool>;

template <bool All, BooleanVector T>
[[nodiscard]] Bool reduce_boolean(const T &value) {
    using V = dsl_value_type_t<T>;
    auto mask = as_value<V>(value); // One snapshot even for a mutable vector.
    return [&]<std::size_t... I>(std::index_sequence<I...>) {
        if constexpr (All)
            return (... & mask.template get<I>());
        else
            return (... | mask.template get<I>());
    }(std::make_index_sequence<is_vec<V>::size>{});
}
} // namespace detail

// These are reductions of evaluated conditions. Use a device branch to
// guard a resource access or other operation that must not execute.
template <detail::Predicate... P>
    requires(sizeof...(P) != 0)
[[nodiscard]] Bool all(const P &...conditions) {
    return (... & detail::as_value<bool>(conditions));
}
template <detail::Predicate... P>
    requires(sizeof...(P) != 0)
[[nodiscard]] Bool any(const P &...conditions) {
    return (... | detail::as_value<bool>(conditions));
}
template <detail::BooleanVector T> [[nodiscard]] Bool all(const T &mask) { return detail::reduce_boolean<true>(mask); }
template <detail::BooleanVector T> [[nodiscard]] Bool any(const T &mask) { return detail::reduce_boolean<false>(mask); }
template <typename... P>
    requires requires(const P &...conditions) { dsl::any(conditions...); }
[[nodiscard]] Bool none(const P &...conditions) {
    return !dsl::any(conditions...);
}

namespace detail {

template <typename Scalar, std::size_t N, typename... Values>
[[nodiscard]] Value<Vec<Scalar, N>> make_vector(Values &&...values) {
    static_assert(sizeof...(Values) == N);
    std::array<Value<Scalar>, N> expressions{as_value<Scalar>(std::forward<Values>(values))...};
    auto &builder = expressions.front().builder();
    std::array<ast::ExprId, 4> nodes{ast::invalid_expr, ast::invalid_expr, ast::invalid_expr, ast::invalid_expr};
    for (std::size_t i = 0; i < N; ++i) {
        nodes[i] = expressions[i].node();
    }
    return detail::materialize<Vec<Scalar, N>>(
        builder, builder.construct(runes::type_of<Vec<Scalar, N>>(), nodes, static_cast<std::uint32_t>(N)));
}

} // namespace detail

template <typename X, typename Y> [[nodiscard]] Value<float2> make_float2(X &&x, Y &&y) {
    return detail::make_vector<float, 2>(std::forward<X>(x), std::forward<Y>(y));
}
template <typename X, typename Y, typename Z> [[nodiscard]] Value<float3> make_float3(X &&x, Y &&y, Z &&z) {
    return detail::make_vector<float, 3>(std::forward<X>(x), std::forward<Y>(y), std::forward<Z>(z));
}
template <typename X, typename Y, typename Z, typename W>
[[nodiscard]] Value<float4> make_float4(X &&x, Y &&y, Z &&z, W &&w) {
    return detail::make_vector<float, 4>(std::forward<X>(x), std::forward<Y>(y), std::forward<Z>(z),
                                         std::forward<W>(w));
}
template <typename XYZ, typename W>
    requires(std::same_as<detail::operand_t<XYZ>, float3> && std::same_as<detail::operand_t<W>, float>)
[[nodiscard]] Float4 make_float4(XYZ &&xyz, W &&w) {
    const auto v = detail::as_value<float3>(std::forward<XYZ>(xyz));
    return make_float4(v.x, v.y, v.z, std::forward<W>(w));
}
template <typename X, typename Y> [[nodiscard]] Value<uint2> make_uint2(X &&x, Y &&y) {
    return detail::make_vector<std::uint32_t, 2>(std::forward<X>(x), std::forward<Y>(y));
}
template <typename X, typename Y, typename Z> [[nodiscard]] Value<uint3> make_uint3(X &&x, Y &&y, Z &&z) {
    return detail::make_vector<std::uint32_t, 3>(std::forward<X>(x), std::forward<Y>(y), std::forward<Z>(z));
}

template <typename X, typename Y, typename Z, typename W>
[[nodiscard]] Value<uint4> make_uint4(X &&x, Y &&y, Z &&z, W &&w) {
    return detail::make_vector<std::uint32_t, 4>(std::forward<X>(x), std::forward<Y>(y), std::forward<Z>(z),
                                                 std::forward<W>(w));
}

template <typename... Columns>
    requires(sizeof...(Columns) == 2u)
[[nodiscard]] Value<float2x2> make_float2x2(Columns &&...columns) {
    std::array<Value<float2>, 2> expressions{detail::as_value<float2>(std::forward<Columns>(columns))...};
    auto &builder = expressions.front().builder();
    std::array<ast::ExprId, 4> nodes{expressions[0].node(), expressions[1].node(), ast::invalid_expr,
                                     ast::invalid_expr};
    return detail::materialize<float2x2>(builder, builder.construct(runes::type_of<float2x2>(), nodes, 2u));
}

template <typename... Columns>
    requires(sizeof...(Columns) == 3u)
[[nodiscard]] Value<float3x3> make_float3x3(Columns &&...columns) {
    std::array<Value<float3>, 3> expressions{detail::as_value<float3>(std::forward<Columns>(columns))...};
    auto &builder = expressions.front().builder();
    std::array<ast::ExprId, 4> nodes{ast::invalid_expr, ast::invalid_expr, ast::invalid_expr, ast::invalid_expr};
    for (std::size_t i = 0; i < expressions.size(); ++i) {
        nodes[i] = expressions[i].node();
    }
    return detail::materialize<float3x3>(builder, builder.construct(runes::type_of<float3x3>(), nodes, 3u));
}

template <typename... Columns>
    requires(sizeof...(Columns) == 4u)
[[nodiscard]] Value<float4x4> make_float4x4(Columns &&...columns) {
    std::array<Value<float4>, 4> expressions{detail::as_value<float4>(std::forward<Columns>(columns))...};
    auto &builder = expressions.front().builder();
    std::array<ast::ExprId, 4> nodes{ast::invalid_expr, ast::invalid_expr, ast::invalid_expr, ast::invalid_expr};
    for (std::size_t i = 0; i < expressions.size(); ++i) {
        nodes[i] = expressions[i].node();
    }
    return detail::materialize<float4x4>(builder, builder.construct(runes::type_of<float4x4>(), nodes, 4u));
}

template <std::size_t Index, typename T, std::size_t N>
    requires(Index < N)
[[nodiscard]] Value<T> extract(const Value<Vec<T, N>> &vector) {
    auto &builder = vector.builder();
    return detail::materialize<T>(
        builder, builder.extract(vector.node(), static_cast<std::uint32_t>(Index), runes::type_of<T>()));
}

template <std::size_t Index, std::size_t N>
    requires(Index < N)
[[nodiscard]] Value<FloatVec<N>> extract(const Value<FloatMatrix<N>> &matrix) {
    auto &builder = matrix.builder();
    return detail::materialize<FloatVec<N>>(
        builder, builder.extract(matrix.node(), static_cast<std::uint32_t>(Index), runes::type_of<FloatVec<N>>()));
}

template <std::size_t Index, DslPrimitive T>
    requires requires(const Value<T> &value) { extract<Index>(value); }
[[nodiscard]] auto extract(const Var<T> &value) {
    return extract<Index>(value.load());
}

} // namespace runes::dsl
