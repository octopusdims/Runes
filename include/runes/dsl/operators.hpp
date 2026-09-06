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

template<typename L, typename R> requires detail::BinaryOperands<L, R>
[[nodiscard]] auto operator+(L &&lhs, R &&rhs) {
    using T = detail::binary_value_t<L, R>;
    static_assert(ir::type_of<T>().scalar != ir::ScalarKind::bool_,
                  "Runes arithmetic operators do not accept bool values");
    return detail::arithmetic(ir::BinaryOp::add, std::forward<L>(lhs), std::forward<R>(rhs));
}
template<typename L, typename R> requires detail::BinaryOperands<L, R>
[[nodiscard]] auto operator-(L &&lhs, R &&rhs) {
    using T = detail::binary_value_t<L, R>;
    static_assert(ir::type_of<T>().scalar != ir::ScalarKind::bool_,
                  "Runes arithmetic operators do not accept bool values");
    return detail::arithmetic(ir::BinaryOp::subtract, std::forward<L>(lhs), std::forward<R>(rhs));
}
template<typename L, typename R> requires detail::BinaryOperands<L, R>
[[nodiscard]] auto operator*(L &&lhs, R &&rhs) {
    using T = detail::binary_value_t<L, R>;
    static_assert(ir::type_of<T>().scalar != ir::ScalarKind::bool_,
                  "Runes arithmetic operators do not accept bool values");
    return detail::arithmetic(ir::BinaryOp::multiply, std::forward<L>(lhs), std::forward<R>(rhs));
}
template<typename L, typename R> requires detail::BinaryOperands<L, R>
[[nodiscard]] auto operator/(L &&lhs, R &&rhs) {
    using T = detail::binary_value_t<L, R>;
    static_assert(ir::type_of<T>().scalar != ir::ScalarKind::bool_,
                  "Runes arithmetic operators do not accept bool values");
    static_assert(!is_float_matrix_v<T>,
                  "Runes v0.1 does not define matrix division");
    return detail::arithmetic(ir::BinaryOp::divide, std::forward<L>(lhs), std::forward<R>(rhs));
}
template<typename L, typename R> requires detail::BinaryOperands<L, R>
[[nodiscard]] auto operator%(L &&lhs, R &&rhs) {
    using T = detail::binary_value_t<L, R>;
    static_assert(std::same_as<T, std::int32_t> || std::same_as<T, std::uint32_t>,
                  "Runes modulo requires an integer type");
    return detail::arithmetic(ir::BinaryOp::modulo, std::forward<L>(lhs), std::forward<R>(rhs));
}

template<typename L, typename R> requires detail::BinaryOperands<L, R>
[[nodiscard]] auto operator&(L &&lhs, R &&rhs) {
    using T = detail::binary_value_t<L, R>;
    static_assert(std::same_as<T, std::int32_t> || std::same_as<T, std::uint32_t>,
                  "Runes bitwise operations require an integer type");
    return detail::arithmetic(ir::BinaryOp::bit_and, std::forward<L>(lhs), std::forward<R>(rhs));
}
template<typename L, typename R> requires detail::BinaryOperands<L, R>
[[nodiscard]] auto operator|(L &&lhs, R &&rhs) {
    using T = detail::binary_value_t<L, R>;
    static_assert(std::same_as<T, std::int32_t> || std::same_as<T, std::uint32_t>,
                  "Runes bitwise operations require an integer type");
    return detail::arithmetic(ir::BinaryOp::bit_or, std::forward<L>(lhs), std::forward<R>(rhs));
}
template<typename L, typename R> requires detail::BinaryOperands<L, R>
[[nodiscard]] auto operator^(L &&lhs, R &&rhs) {
    using T = detail::binary_value_t<L, R>;
    static_assert(std::same_as<T, std::int32_t> || std::same_as<T, std::uint32_t>,
                  "Runes bitwise operations require an integer type");
    return detail::arithmetic(ir::BinaryOp::bit_xor, std::forward<L>(lhs), std::forward<R>(rhs));
}

[[nodiscard]] inline Expr<bool> logical_and(const Expr<bool> &lhs,
                                            const Expr<bool> &rhs) {
    return detail::arithmetic(ir::BinaryOp::logical_and, lhs, rhs);
}
[[nodiscard]] inline Expr<bool> logical_or(const Expr<bool> &lhs,
                                           const Expr<bool> &rhs) {
    return detail::arithmetic(ir::BinaryOp::logical_or, lhs, rhs);
}
[[nodiscard]] inline Expr<bool> operator&&(const Expr<bool> &lhs,
                                           const Expr<bool> &rhs) {
    return logical_and(lhs, rhs);
}
[[nodiscard]] inline Expr<bool> operator||(const Expr<bool> &lhs,
                                           const Expr<bool> &rhs) {
    return logical_or(lhs, rhs);
}

template<typename L, typename R> requires detail::BinaryOperands<L, R>
[[nodiscard]] auto operator==(L &&lhs, R &&rhs) {
    return detail::comparison(ir::BinaryOp::equal, std::forward<L>(lhs), std::forward<R>(rhs));
}
template<typename L, typename R> requires detail::BinaryOperands<L, R>
[[nodiscard]] auto operator!=(L &&lhs, R &&rhs) {
    return detail::comparison(ir::BinaryOp::not_equal, std::forward<L>(lhs), std::forward<R>(rhs));
}
template<typename L, typename R> requires detail::BinaryOperands<L, R>
[[nodiscard]] auto operator<(L &&lhs, R &&rhs) {
    using T = detail::binary_value_t<L, R>;
    static_assert(ir::type_of<T>().scalar != ir::ScalarKind::bool_,
                  "Runes ordered comparisons do not accept bool values");
    return detail::comparison(ir::BinaryOp::less, std::forward<L>(lhs), std::forward<R>(rhs));
}
template<typename L, typename R> requires detail::BinaryOperands<L, R>
[[nodiscard]] auto operator<=(L &&lhs, R &&rhs) {
    using T = detail::binary_value_t<L, R>;
    static_assert(ir::type_of<T>().scalar != ir::ScalarKind::bool_,
                  "Runes ordered comparisons do not accept bool values");
    return detail::comparison(ir::BinaryOp::less_equal, std::forward<L>(lhs), std::forward<R>(rhs));
}
template<typename L, typename R> requires detail::BinaryOperands<L, R>
[[nodiscard]] auto operator>(L &&lhs, R &&rhs) {
    using T = detail::binary_value_t<L, R>;
    static_assert(ir::type_of<T>().scalar != ir::ScalarKind::bool_,
                  "Runes ordered comparisons do not accept bool values");
    return detail::comparison(ir::BinaryOp::greater, std::forward<L>(lhs), std::forward<R>(rhs));
}
template<typename L, typename R> requires detail::BinaryOperands<L, R>
[[nodiscard]] auto operator>=(L &&lhs, R &&rhs) {
    using T = detail::binary_value_t<L, R>;
    static_assert(ir::type_of<T>().scalar != ir::ScalarKind::bool_,
                  "Runes ordered comparisons do not accept bool values");
    return detail::comparison(ir::BinaryOp::greater_equal, std::forward<L>(lhs), std::forward<R>(rhs));
}

template<DslPrimitive T>
[[nodiscard]] Expr<T> operator-(const Expr<T> &value) {
    static_assert(ir::type_of<T>().scalar != ir::ScalarKind::bool_,
                  "Runes arithmetic operators do not accept bool values");
    return Expr<T>{value.builder(), value.builder().unary(ir::UnaryOp::negate, value.node(),
                                                          ir::type_of<T>())};
}

template<typename T>
    requires(std::same_as<T, std::int32_t> || std::same_as<T, std::uint32_t>)
[[nodiscard]] Expr<T> operator~(const Expr<T> &value) {
    return Expr<T>{value.builder(), value.builder().unary(ir::UnaryOp::bit_not,
                                                          value.node(),
                                                          ir::type_of<T>())};
}

template<DslPrimitive To, typename From>
    requires(detail::is_dsl_value_v<From>)
[[nodiscard]] Expr<To> cast(
    From &&value,
    const std::source_location &where = std::source_location::current()) {
    using Source = detail::dsl_value_type_t<From>;
    constexpr auto source_type = ir::type_of<Source>();
    constexpr auto target_type = ir::type_of<To>();
    static_assert(source_type.lanes == target_type.lanes &&
                      source_type.columns == target_type.columns,
                  "Runes casts preserve vector and matrix shape");
    static_assert(!source_type.is_matrix() && !target_type.is_matrix(),
                  "matrix element casts are deferred beyond v0.1");
    auto expression = detail::as_expr<Source>(std::forward<From>(value));
    return Expr<To>{expression.builder(),
                    expression.builder().cast(expression.node(), target_type,
                                              SourceLocation::current(where))};
}

[[nodiscard]] inline Expr<bool> operator!(const Expr<bool> &value) {
    return Expr<bool>{value.builder(), value.builder().unary(ir::UnaryOp::logical_not,
                                                             value.node(), ir::type_of<bool>())};
}

namespace detail {

template<typename Scalar, std::size_t N, typename... Values>
[[nodiscard]] Expr<Vec<Scalar, N>> make_vector(Values &&...values) {
    static_assert(sizeof...(Values) == N);
    std::array<Expr<Scalar>, N> expressions{
        as_expr<Scalar>(std::forward<Values>(values))...};
    auto &builder = expressions.front().builder();
    std::array<ir::NodeId, 4> nodes{ir::invalid_node, ir::invalid_node,
                                    ir::invalid_node, ir::invalid_node};
    for (std::size_t i = 0; i < N; ++i) {
        if (&expressions[i].builder() != &builder) {
            throw BuildFailure{Error{.code = ErrorCode::invalid_program,
                                     .message = "vector components belong to different kernels"}};
        }
        nodes[i] = expressions[i].node();
    }
    return Expr<Vec<Scalar, N>>{
        builder, builder.construct(ir::type_of<Vec<Scalar, N>>(), nodes,
                                   static_cast<std::uint32_t>(N))};
}

} // namespace detail

template<typename X, typename Y>
[[nodiscard]] Expr<float2> make_float2(X &&x, Y &&y) {
    return detail::make_vector<float, 2>(std::forward<X>(x), std::forward<Y>(y));
}
template<typename X, typename Y, typename Z>
[[nodiscard]] Expr<float3> make_float3(X &&x, Y &&y, Z &&z) {
    return detail::make_vector<float, 3>(std::forward<X>(x), std::forward<Y>(y),
                                         std::forward<Z>(z));
}
template<typename X, typename Y, typename Z, typename W>
[[nodiscard]] Expr<float4> make_float4(X &&x, Y &&y, Z &&z, W &&w) {
    return detail::make_vector<float, 4>(std::forward<X>(x), std::forward<Y>(y),
                                         std::forward<Z>(z), std::forward<W>(w));
}
template<typename X, typename Y>
[[nodiscard]] Expr<uint2> make_uint2(X &&x, Y &&y) {
    return detail::make_vector<std::uint32_t, 2>(std::forward<X>(x), std::forward<Y>(y));
}
template<typename X, typename Y, typename Z>
[[nodiscard]] Expr<uint3> make_uint3(X &&x, Y &&y, Z &&z) {
    return detail::make_vector<std::uint32_t, 3>(std::forward<X>(x), std::forward<Y>(y),
                                                 std::forward<Z>(z));
}

template<typename... Columns>
    requires(sizeof...(Columns) == 2u)
[[nodiscard]] Expr<float2x2> make_float2x2(Columns &&...columns) {
    std::array<Expr<float2>, 2> expressions{
        detail::as_expr<float2>(std::forward<Columns>(columns))...};
    auto &builder = expressions.front().builder();
    std::array<ir::NodeId, 4> nodes{expressions[0].node(), expressions[1].node(),
                                    ir::invalid_node, ir::invalid_node};
    return Expr<float2x2>{
        builder, builder.construct(ir::type_of<float2x2>(), nodes, 2u)};
}

template<typename... Columns>
    requires(sizeof...(Columns) == 3u)
[[nodiscard]] Expr<float3x3> make_float3x3(Columns &&...columns) {
    std::array<Expr<float3>, 3> expressions{
        detail::as_expr<float3>(std::forward<Columns>(columns))...};
    auto &builder = expressions.front().builder();
    std::array<ir::NodeId, 4> nodes{ir::invalid_node, ir::invalid_node,
                                    ir::invalid_node, ir::invalid_node};
    for (std::size_t i = 0; i < expressions.size(); ++i) {
        nodes[i] = expressions[i].node();
    }
    return Expr<float3x3>{
        builder, builder.construct(ir::type_of<float3x3>(), nodes, 3u)};
}

template<typename... Columns>
    requires(sizeof...(Columns) == 4u)
[[nodiscard]] Expr<float4x4> make_float4x4(Columns &&...columns) {
    std::array<Expr<float4>, 4> expressions{
        detail::as_expr<float4>(std::forward<Columns>(columns))...};
    auto &builder = expressions.front().builder();
    std::array<ir::NodeId, 4> nodes{ir::invalid_node, ir::invalid_node,
                                    ir::invalid_node, ir::invalid_node};
    for (std::size_t i = 0; i < expressions.size(); ++i) {
        nodes[i] = expressions[i].node();
    }
    return Expr<float4x4>{
        builder, builder.construct(ir::type_of<float4x4>(), nodes, 4u)};
}

template<std::size_t Index, typename T, std::size_t N>
    requires(Index < N)
[[nodiscard]] Expr<T> extract(const Expr<Vec<T, N>> &vector) {
    return Expr<T>{vector.builder(),
                   vector.builder().extract(vector.node(), static_cast<std::uint32_t>(Index),
                                            ir::type_of<T>())};
}

template<std::size_t Index, std::size_t N>
    requires(Index < N)
[[nodiscard]] Expr<FloatVec<N>> extract(const Expr<FloatMatrix<N>> &matrix) {
    return Expr<FloatVec<N>>{
        matrix.builder(),
        matrix.builder().extract(matrix.node(), static_cast<std::uint32_t>(Index),
                                 ir::type_of<FloatVec<N>>())};
}


} // namespace runes::dsl
