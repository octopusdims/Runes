#pragma once

#include <stdexcept>

#include <runes/dsl/detail/function_builder.hpp>

namespace runes::dsl {

template<DslPrimitive T>
class Expr {
private:
    detail::FunctionBuilder *_builder{nullptr};
    ir::NodeId _node{ir::invalid_node};
    std::weak_ptr<const ir::Function> _context;

public:
    using value_type = T;

    Expr() = default;
    Expr(detail::FunctionBuilder &builder, ir::NodeId node) noexcept
        : _builder{&builder}, _node{node}, _context{builder.function_ptr()} {}
    Expr(const Expr &) = default;
    Expr(Expr &&) noexcept = default;
    Expr &operator=(const Expr &) = delete;
    Expr &operator=(Expr &&) = delete;

    [[nodiscard]] detail::FunctionBuilder &builder() const {
        auto *current = detail::FunctionBuilder::try_current();
        const auto context = _context.lock();
        if (_builder == nullptr || _node == ir::invalid_node || current != _builder ||
            !context || context.get() != current->function_ptr().get()) {
            throw detail::BuildFailure{Error{.code = ErrorCode::invalid_program,
                .message = "expression is invalid or belongs to a different recording context"}};
        }
        return *_builder;
    }
    [[nodiscard]] ir::NodeId node() const { (void)builder(); return _node; }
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
