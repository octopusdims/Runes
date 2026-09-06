#pragma once

#include <stdexcept>

#include <runes/dsl/detail/function_builder.hpp>

namespace runes::dsl {

template<DslPrimitive T>
class Expr {
private:
    detail::FunctionBuilder *_builder{nullptr};
    ir::NodeId _node{ir::invalid_node};

public:
    using value_type = T;

    Expr() = default;
    Expr(detail::FunctionBuilder &builder, ir::NodeId node) noexcept
        : _builder{&builder}, _node{node} {}

    [[nodiscard]] detail::FunctionBuilder &builder() const {
        if (_builder == nullptr || _node == ir::invalid_node) {
            throw std::logic_error{"invalid Runes expression"};
        }
        return *_builder;
    }
    [[nodiscard]] ir::NodeId node() const noexcept { return _node; }
};

namespace detail {

template<DslPrimitive T>
struct is_expr<Expr<T>> : std::true_type {};

template<DslPrimitive T>
struct dsl_value_type<Expr<T>> { using type = T; };

template<DslPrimitive T>
[[nodiscard]] Expr<T> literal_expr(T value,
                                   SourceLocation location = SourceLocation::current()) {
    auto &builder = FunctionBuilder::current();
    return Expr<T>{builder, builder.literal(ir::type_of<T>(), literal_words(value),
                                            std::move(location))};
}

} // namespace detail

} // namespace runes::dsl
