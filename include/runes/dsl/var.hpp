#pragma once
#include <concepts>
#include <cstdint>
#include <source_location>
#include <type_traits>
#include <utility>
#include <runes/dsl/value.hpp>

namespace runes::dsl {
template <DslPrimitive T> class Var;
namespace detail {
template <DslPrimitive T> [[nodiscard]] Var<T> adopt_var(FunctionBuilder &, ir::NodeId) noexcept;
}
// Move-only position handle. Host moves record no IR; values use load/store.
template <DslPrimitive T> class Var {
    detail::FunctionBuilder *_builder{nullptr};
    ir::NodeId _node{ir::invalid_node};
    std::weak_ptr<const ir::Function> _context;
    Var(detail::FunctionBuilder &b, ir::NodeId node) noexcept : _builder{&b}, _node{node}, _context{b.function_ptr()} {}
    template <DslPrimitive U> friend Var<U> detail::adopt_var(detail::FunctionBuilder &, ir::NodeId) noexcept;

  public:
    using value_type = T;
    explicit Var(const std::source_location &where = std::source_location::current()) {
        _builder = &detail::FunctionBuilder::current();
        _context = _builder->function_ptr();
        _node = _builder->local(ir::type_of<T>(), std::nullopt, SourceLocation::current(where));
    }
    Var(const Var &) = delete;
    Var &operator=(const Var &) = delete;
    Var(Var &&v) noexcept
        : _builder{std::exchange(v._builder, nullptr)}, _node{std::exchange(v._node, ir::invalid_node)},
          _context{std::move(v._context)} {}
    Var &operator=(Var &&) = delete;
    template <typename U>
        requires(detail::is_value_v<U> || (!detail::is_dsl_value_v<U> && std::convertible_to<U, T>))
    Var(U &&initial, const std::source_location &where = std::source_location::current()) {
        auto value = detail::as_value<T>(std::forward<U>(initial));
        _builder = &value.builder();
        _context = _builder->function_ptr();
        _node = _builder->local(ir::type_of<T>(), value.node(), SourceLocation::current(where));
    }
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
        requires(detail::is_value_v<U> || (!detail::is_dsl_value_v<U> && std::convertible_to<U, T>))
    void store(U &&v, const std::source_location &where = std::source_location::current()) {
        auto value = detail::as_value<T>(std::forward<U>(v));
        auto &b = builder();
        if (&b != &value.builder()) {
            throw detail::BuildFailure{Error{.code = ErrorCode::invalid_program,
                                             .message = "stored value belongs to another recording context"}};
        }
        b.assign(_node, value.node(), SourceLocation::current(where));
    }
};
namespace detail {
template <DslPrimitive T> [[nodiscard]] Var<T> adopt_var(FunctionBuilder &b, ir::NodeId node) noexcept {
    return Var<T>{b, node};
}
template <DslPrimitive T> struct is_var<Var<T>> : std::true_type {};
template <DslPrimitive T> struct dsl_value_type<Var<T>> {
    using type = T;
};
template <typename L, typename R, bool LeftIsValue = is_value_v<L>> struct binary_value;
template <typename L, typename R> struct binary_value<L, R, true> {
    using type = dsl_value_type_t<L>;
};
template <typename L, typename R> struct binary_value<L, R, false> {
    using type = dsl_value_type_t<R>;
};
template <typename L, typename R> using binary_value_t = typename binary_value<L, R>::type;
template <typename L, typename R>
concept BinaryOperands = (is_value_v<L> || is_value_v<R>) && requires { typename binary_value_t<L, R>; } &&
                         (is_value_v<L> || (!is_dsl_value_v<L> && std::convertible_to<L, binary_value_t<L, R>>)) &&
                         (is_value_v<R> || (!is_dsl_value_v<R> && std::convertible_to<R, binary_value_t<L, R>>));
template <typename L, typename R>
    requires BinaryOperands<L, R>
[[nodiscard]] auto arithmetic(ir::BinaryOp op, L &&lhs, R &&rhs) {
    using T = binary_value_t<L, R>;
    if constexpr (is_value_v<L> && is_value_v<R>)
        static_assert(std::same_as<dsl_value_type_t<L>, dsl_value_type_t<R>>, "Runes operands must have the same type");
    auto l = as_value<T>(std::forward<L>(lhs));
    auto r = as_value<T>(std::forward<R>(rhs));
    if (&l.builder() != &r.builder())
        throw BuildFailure{Error{.code = ErrorCode::invalid_program, .message = "values belong to different kernels"}};
    return materialize<T>(l.builder(), l.builder().binary(op, l.node(), r.node(), ir::type_of<T>()));
}
template <typename L, typename R>
    requires BinaryOperands<L, R>
[[nodiscard]] auto comparison(ir::BinaryOp op, L &&lhs, R &&rhs) {
    using T = binary_value_t<L, R>;
    static_assert(!is_vec_v<T> && !is_float_matrix_v<T>, "aggregate comparisons are not part of Runes v0.1");
    auto l = as_value<T>(std::forward<L>(lhs));
    auto r = as_value<T>(std::forward<R>(rhs));
    if (&l.builder() != &r.builder())
        throw BuildFailure{Error{.code = ErrorCode::invalid_program, .message = "values belong to different kernels"}};
    return materialize<bool>(l.builder(), l.builder().binary(op, l.node(), r.node(), ir::type_of<bool>()));
}
} // namespace detail
template <typename U>
    requires(!detail::is_dsl_value_v<U>)
Var(U) -> Var<std::conditional_t<std::same_as<std::remove_cvref_t<U>, int>, std::int32_t, std::remove_cvref_t<U>>>;
template <typename U>
    requires detail::is_value_v<U>
Var(U) -> Var<detail::dsl_value_type_t<U>>;
template <DslPrimitive T>
[[nodiscard]] Value<T> load(const Var<T> &v, const std::source_location &where = std::source_location::current()) {
    return v.load(where);
}
template <DslPrimitive T, typename U>
void store(Var<T> &v, U &&value, const std::source_location &where = std::source_location::current()) {
    v.store(std::forward<U>(value), where);
}
template <typename U>
    requires(detail::is_value_v<U> || !detail::is_dsl_value_v<U>)
[[nodiscard]] auto def(U &&v) {
    if constexpr (detail::is_value_v<U>) {
        return std::remove_cvref_t<U>{std::forward<U>(v)};
    } else {
        using T = std::conditional_t<std::same_as<std::remove_cvref_t<U>, int>, std::int32_t, std::remove_cvref_t<U>>;
        return detail::literal_value<T>(static_cast<T>(std::forward<U>(v)));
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
