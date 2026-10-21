#pragma once
#include <source_location>
#include <runes/dsl/detail/record_traits.hpp>
#include <type_traits>
#include <utility>
#include <runes/dsl/detail/function_builder.hpp>

namespace runes::dsl {
template <typename T> class Value;
namespace detail {
template <DslPrimitive T>
[[nodiscard]] ir::NodeId value_literal_node(FunctionBuilder &b, const T &value, const SourceLocation &where) {
    if constexpr (is_float_matrix_v<T>) {
        constexpr auto n = is_float_matrix<T>::size;
        std::array<ir::NodeId, 4> columns{ir::invalid_node, ir::invalid_node, ir::invalid_node, ir::invalid_node};
        for (std::size_t i = 0; i < n; ++i) {
            columns[i] = b.literal(ir::type_of<FloatVec<n>>(), literal_words(value.columns[i]), where);
        }
        return b.construct(ir::type_of<T>(), columns, static_cast<std::uint8_t>(n), where);
    } else {
        return b.literal(ir::type_of<T>(), literal_words(value), where);
    }
}
template <DslPrimitive T> [[nodiscard]] Value<T> adopt_value(FunctionBuilder &, ir::NodeId) noexcept;
} // namespace detail
// Immutable device-value snapshot. Copy/move only copies the recording handle.
template <DslPrimitive T> class Value<T> {
    detail::FunctionBuilder *_builder{nullptr};
    ir::NodeId _node{ir::invalid_node};
    std::weak_ptr<const ir::Function> _context;
    Value(detail::FunctionBuilder &b, ir::NodeId node) noexcept
        : _builder{&b}, _node{node}, _context{b.function_ptr()} {}
    template <DslPrimitive U> friend Value<U> detail::adopt_value(detail::FunctionBuilder &, ir::NodeId) noexcept;

  public:
    using value_type = T;
    Value() : Value{T{}} {}
    Value(T literal, const std::source_location &where = std::source_location::current()) {
        auto &b = detail::FunctionBuilder::current();
        _builder = &b;
        _context = b.function_ptr();
        _node = detail::value_literal_node(b, literal, SourceLocation::current(where));
    }
    Value(const Value &) = default;
    Value(Value &&) noexcept = default;
    Value &operator=(const Value &) = delete;
    Value &operator=(Value &&) = delete;
    [[nodiscard]] detail::FunctionBuilder &builder() const {
        auto *current = detail::FunctionBuilder::try_current();
        const auto context = _context.lock();
        if (!_builder || _node == ir::invalid_node || current != _builder || !context ||
            context.get() != current->function_ptr().get()) {
            throw detail::BuildFailure{
                Error{.code = ErrorCode::invalid_program,
                      .message = "value is invalid or belongs to a different recording context"}};
        }
        return *_builder;
    }
    [[nodiscard]] ir::NodeId node() const {
        (void)builder();
        return _node;
    }
};
namespace detail {
template <DslPrimitive T> [[nodiscard]] Value<T> adopt_value(FunctionBuilder &b, ir::NodeId node) noexcept {
    return Value<T>{b, node};
}
template <DslPrimitive T> struct is_value<Value<T>> : std::true_type {};
template <DslPrimitive T> struct dsl_value_type<Value<T>> {
    using type = T;
};
template <DslPrimitive T>
[[nodiscard]] Value<T> literal_value(T v, SourceLocation location = SourceLocation::current()) {
    auto &b = FunctionBuilder::current();
    return adopt_value<T>(b, value_literal_node(b, v, location));
}
template <DslPrimitive T>
[[nodiscard]] Value<T> materialize(FunctionBuilder &b, ir::NodeId node, SourceLocation location = {}) {
    // Immutable snapshot anchor: this local is never exposed as a Var.
    return adopt_value<T>(b, b.definition(ir::type_of<T>(), node, std::move(location)));
}
template <DslPrimitive T> [[nodiscard]] Value<T> as_value(const Value<T> &v) { return v; }
template <DslPrimitive T, typename U>
    requires(!is_dsl_value_v<U> && std::convertible_to<U, T>)
[[nodiscard]] Value<T> as_value(U &&v) {
    return literal_value<T>(static_cast<T>(std::forward<U>(v)));
}
} // namespace detail
} // namespace runes::dsl
