#pragma once

#include <concepts>
#include <cstdint>
#include <source_location>
#include <type_traits>
#include <utility>

#include <runes/dsl/expr.hpp>

namespace runes::dsl {

template<DslPrimitive T> class Var;
namespace detail {
template<DslPrimitive T>
[[nodiscard]] Var<T> materialize(FunctionBuilder &builder, ir::NodeId value,
                               SourceLocation location = {});
}

template<DslPrimitive T>
class Var {
private:
    detail::FunctionBuilder *_builder{nullptr};
    ir::NodeId _node{ir::invalid_node};
    std::weak_ptr<const ir::Function> _context;

public:
    using value_type = T;

    Var(detail::FunctionBuilder &builder, ir::NodeId node) noexcept
        : _builder{&builder}, _node{node}, _context{builder.function_ptr()} {}

    explicit Var(const std::source_location &where = std::source_location::current()) {
        _builder = &detail::FunctionBuilder::current();
        _context = _builder->function_ptr();
        _node = _builder->local(ir::type_of<T>(), std::nullopt, SourceLocation::current(where));
    }

    Var(const Var &other) : Var{static_cast<Expr<T>>(other)} {}
    Var(Var &&other) : Var{static_cast<Expr<T>>(other)} {}
    Var &operator=(const Var &other) { return *this = static_cast<Expr<T>>(other); }
    Var &operator=(Var &&other) { return *this = static_cast<Expr<T>>(other); }

    template<typename U>
        requires(!std::same_as<std::remove_cvref_t<U>, Var<T>> &&
                 (detail::is_dsl_value_v<U> || std::convertible_to<U, T>))
    Var(U &&initial, const std::source_location &where = std::source_location::current());

    [[nodiscard]] operator Expr<T>() const { return Expr<T>{builder(), _node}; }
    [[nodiscard]] detail::FunctionBuilder &builder() const {
        auto *current = detail::FunctionBuilder::try_current();
        auto context = _context.lock();
        if (current != _builder || !context || !current ||
            context.get() != current->function_ptr().get()) {
            throw detail::BuildFailure{Error{.code = ErrorCode::invalid_program,
                .message = "variable belongs to a different or expired recording context"}};
        }
        return *current;
    }
    [[nodiscard]] ir::NodeId node() const { (void)builder(); return _node; }

    template<typename U>
        requires(detail::is_dsl_value_v<U> || std::convertible_to<U, T>)
    Var &operator=(U &&value);

    template<typename U>
    Var &operator+=(U &&value);
    template<typename U>
    Var &operator-=(U &&value);
    template<typename U>
    Var &operator*=(U &&value);
};

namespace detail {

template<DslPrimitive T>
[[nodiscard]] Var<T> materialize(FunctionBuilder &builder, ir::NodeId value,
                               SourceLocation location) {
    return Var<T>{builder, builder.local(ir::type_of<T>(), value, std::move(location))};
}

template<DslPrimitive T>
struct is_var<Var<T>> : std::true_type {};

template<DslPrimitive T>
struct dsl_value_type<Var<T>> { using type = T; };

template<DslPrimitive T>
[[nodiscard]] Expr<T> as_expr(const Expr<T> &value) { return value; }

template<DslPrimitive T>
[[nodiscard]] Expr<T> as_expr(const Var<T> &value) { return static_cast<Expr<T>>(value); }

template<DslPrimitive T, typename U>
    requires(!is_dsl_value_v<U> && std::convertible_to<U, T>)
[[nodiscard]] Expr<T> as_expr(U &&value) {
    return literal_expr<T>(static_cast<T>(std::forward<U>(value)));
}

template<typename L, typename R, bool LeftIsDsl = is_dsl_value_v<L>>
struct binary_value;

template<typename L, typename R>
struct binary_value<L, R, true> { using type = dsl_value_type_t<L>; };

template<typename L, typename R>
struct binary_value<L, R, false> { using type = dsl_value_type_t<R>; };

template<typename L, typename R>
using binary_value_t = typename binary_value<L, R>::type;

template<typename L, typename R>
concept BinaryOperands = (is_dsl_value_v<L> || is_dsl_value_v<R>) &&
                         requires { typename binary_value_t<L, R>; } &&
                         (is_dsl_value_v<L> || std::convertible_to<L, binary_value_t<L, R>>) &&
                         (is_dsl_value_v<R> || std::convertible_to<R, binary_value_t<L, R>>);

template<typename L, typename R>
    requires BinaryOperands<L, R>
[[nodiscard]] auto arithmetic(ir::BinaryOp op, L &&lhs, R &&rhs) {
    using T = binary_value_t<L, R>;
    if constexpr (is_dsl_value_v<L> && is_dsl_value_v<R>) {
        static_assert(std::same_as<dsl_value_type_t<L>, dsl_value_type_t<R>>,
                      "Runes binary operands must have the same type");
    }
    auto l = as_expr<T>(std::forward<L>(lhs));
    auto r = as_expr<T>(std::forward<R>(rhs));
    if (&l.builder() != &r.builder()) {
        throw BuildFailure{Error{.code = ErrorCode::invalid_program,
                                 .message = "expressions belong to different kernels"}};
    }
    return materialize<T>(l.builder(), l.builder().binary(op, l.node(), r.node(), ir::type_of<T>()));
}

template<typename L, typename R>
    requires BinaryOperands<L, R>
[[nodiscard]] auto comparison(ir::BinaryOp op, L &&lhs, R &&rhs) {
    using T = binary_value_t<L, R>;
    static_assert(!is_vec_v<T> && !is_float_matrix_v<T>,
                  "aggregate comparisons are not part of Runes v0.1");
    auto l = as_expr<T>(std::forward<L>(lhs));
    auto r = as_expr<T>(std::forward<R>(rhs));
    if (&l.builder() != &r.builder()) {
        throw BuildFailure{Error{.code = ErrorCode::invalid_program,
                                 .message = "expressions belong to different kernels"}};
    }
    return materialize<bool>(l.builder(), l.builder().binary(op, l.node(), r.node(), ir::type_of<bool>()));
}

} // namespace detail

template<typename U> requires(!detail::is_dsl_value_v<U>)
Var(U) -> Var<std::conditional_t<std::same_as<std::remove_cvref_t<U>, int>, std::int32_t,
                                 std::remove_cvref_t<U>>>;
template<typename U> requires(detail::is_dsl_value_v<U>)
Var(U) -> Var<detail::dsl_value_type_t<U>>;

template<typename U>
    requires(detail::is_dsl_value_v<U> ||
             DslPrimitive<std::conditional_t<std::same_as<std::remove_cvref_t<U>, int>,
                                             std::int32_t, std::remove_cvref_t<U>>>)
[[nodiscard]] auto def(U &&value) {
    if constexpr (detail::is_dsl_value_v<U>) {
        using T = detail::dsl_value_type_t<U>;
        return Var<T>{detail::as_expr<T>(std::forward<U>(value))};
    } else {
        using Raw = std::remove_cvref_t<U>;
        using T = std::conditional_t<std::same_as<Raw, int>, std::int32_t, Raw>;
        return Var<T>{static_cast<T>(value)};
    }
}

template<DslPrimitive T>
template<typename U>
    requires(!std::same_as<std::remove_cvref_t<U>, Var<T>> &&
             (detail::is_dsl_value_v<U> || std::convertible_to<U, T>))
Var<T>::Var(U &&initial, const std::source_location &where) {
    _builder = &detail::FunctionBuilder::current();
    _context = _builder->function_ptr();
    auto expression = detail::as_expr<T>(std::forward<U>(initial));
    _node = _builder->local(ir::type_of<T>(), expression.node(), SourceLocation::current(where));
}

template<DslPrimitive T>
template<typename U>
    requires(detail::is_dsl_value_v<U> || std::convertible_to<U, T>)
Var<T> &Var<T>::operator=(U &&value) {
    auto expression = detail::as_expr<T>(std::forward<U>(value));
    builder().assign(_node, expression.node(), SourceLocation::current());
    return *this;
}


template<DslPrimitive T>
template<typename U>
Var<T> &Var<T>::operator+=(U &&value) {
    static_assert(ir::type_of<T>().scalar != ir::ScalarKind::bool_,
                  "Runes arithmetic operators do not accept bool values");
    return *this = detail::arithmetic(ir::BinaryOp::add,
                                      static_cast<Expr<T>>(*this),
                                      std::forward<U>(value));
}

template<DslPrimitive T>
template<typename U>
Var<T> &Var<T>::operator-=(U &&value) {
    static_assert(ir::type_of<T>().scalar != ir::ScalarKind::bool_,
                  "Runes arithmetic operators do not accept bool values");
    return *this = detail::arithmetic(ir::BinaryOp::subtract,
                                      static_cast<Expr<T>>(*this),
                                      std::forward<U>(value));
}

template<DslPrimitive T>
template<typename U>
Var<T> &Var<T>::operator*=(U &&value) {
    static_assert(ir::type_of<T>().scalar != ir::ScalarKind::bool_,
                  "Runes arithmetic operators do not accept bool values");
    return *this = detail::arithmetic(ir::BinaryOp::multiply,
                                      static_cast<Expr<T>>(*this),
                                      std::forward<U>(value));
}

using Bool = Var<bool>;
using Int = Var<std::int32_t>;
using UInt = Var<std::uint32_t>;
using Float = Var<float>;
using Bool2 = Var<bool2>;
using Bool3 = Var<bool3>;
using Bool4 = Var<bool4>;
using Int2 = Var<int2>;
using Int3 = Var<int3>;
using Int4 = Var<int4>;
using UInt2 = Var<uint2>;
using UInt3 = Var<uint3>;
using UInt4 = Var<uint4>;
using Float2 = Var<float2>;
using Float3 = Var<float3>;
using Float4 = Var<float4>;

} // namespace runes::dsl
