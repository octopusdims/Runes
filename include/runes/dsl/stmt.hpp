#pragma once

#include <cstdint>
#include <functional>
#include <source_location>
#include <utility>

#include <runes/dsl/operators.hpp>

namespace runes::dsl {

namespace detail {

class IfChain;

class IfBuilder {
private:
    Expr<bool> _condition;
    SourceLocation _location;

public:
    IfBuilder(Expr<bool> condition, SourceLocation location)
        : _condition{condition}, _location{std::move(location)} {}

    template<typename Body>
    IfChain operator%(Body &&body);
};

class ElseIfBuilder;

class IfChain {
private:
    FunctionBuilder *_builder;
    ir::BlockId _parent;
    std::size_t _statement;

    friend class ElseIfBuilder;

public:
    IfChain(FunctionBuilder &builder, ir::BlockId parent, std::size_t statement)
        : _builder{&builder}, _parent{parent}, _statement{statement} {}

    template<typename Body>
    void operator/(Body &&body) {
        auto block = _builder->create_block();
        _builder->function().block(_parent).statements[_statement].else_body = block;
        _builder->push_block(block);
        std::invoke(std::forward<Body>(body));
        _builder->pop_block();
    }

    template<typename Condition>
    ElseIfBuilder operator*(Condition &&condition);
};

class ElseIfBuilder {
private:
    IfChain _chain;
    std::function<Expr<bool>()> _condition;

public:
    template<typename Condition>
    ElseIfBuilder(IfChain chain, Condition &&condition)
        : _chain{std::move(chain)}, _condition{std::forward<Condition>(condition)} {}

    template<typename Body>
    IfChain operator%(Body &&body);
};

template<typename Body>
IfChain IfBuilder::operator%(Body &&body) {
    auto &builder = _condition.builder();
    const auto parent = builder.current_block();
    const auto body_block = builder.create_block();
    const auto statement_index = builder.function().block(parent).statements.size();
    builder.append_statement(ir::Statement{
        .kind = ir::StatementKind::if_,
        .operands = {_condition.node(), ir::invalid_node, ir::invalid_node, ir::invalid_node},
        .body = body_block,
        .location = std::move(_location),
    });
    builder.push_block(body_block);
    std::invoke(std::forward<Body>(body));
    builder.pop_block();
    return IfChain{builder, parent, statement_index};
}

template<typename Condition>
ElseIfBuilder IfChain::operator*(Condition &&condition) {
    return ElseIfBuilder{*this, std::forward<Condition>(condition)};
}

template<typename Body>
IfChain ElseIfBuilder::operator%(Body &&body) {
    auto &builder = FunctionBuilder::current();
    _chain.operator/([&] {
        auto condition = _condition();
        IfBuilder nested{condition, SourceLocation::current()};
        auto nested_chain = nested % std::forward<Body>(body);
        // Return metadata for the nested if. The nested statement is the final
        // statement appended to this else block.
        (void)nested_chain;
    });
    auto &outer_stmt = builder.function().block(_chain._parent).statements[_chain._statement];
    const auto else_block = outer_stmt.else_body;
    auto nested_index = builder.function().block(else_block).statements.size() - 1u;
    return IfChain{builder, else_block, nested_index};
}

template<typename Predicate>
class WhileBuilder {
private:
    Predicate _predicate;
    SourceLocation _location;

public:
    WhileBuilder(Predicate predicate, SourceLocation location)
        : _predicate{std::move(predicate)}, _location{std::move(location)} {
        static_assert(std::invocable<Predicate &>,
                      "while_ requires a zero-argument predicate lambda");
    }

    template<typename Body>
    void operator%(Body &&body) {
        auto &builder = FunctionBuilder::current();
        auto block = builder.create_block();
        builder.append_statement(ir::Statement{
            .kind = ir::StatementKind::loop,
            .body = block,
            .location = _location,
        });
        builder.push_block(block);
        // Record the predicate once inside the loop: every device iteration,
        // including a continue, executes its statements before testing the result.
        auto condition = std::invoke(_predicate);
        static_assert(is_dsl_value_v<decltype(condition)> &&
                          std::same_as<dsl_value_type_t<decltype(condition)>, bool>,
                      "while_ predicate must return a scalar DSL boolean");
        (void)(IfBuilder{!condition, _location} % [&] { builder.break_(_location); });
        std::invoke(std::forward<Body>(body));
        builder.pop_block();
    }
};

class LoopBuilder {
private:
    SourceLocation _location;

public:
    explicit LoopBuilder(SourceLocation location) : _location{std::move(location)} {}

    template<typename Body>
    void operator%(Body &&body) {
        auto &builder = FunctionBuilder::current();
        auto block = builder.create_block();
        builder.append_statement(ir::Statement{.kind = ir::StatementKind::loop,
                                                .body = block,
                                                .location = std::move(_location)});
        builder.push_block(block);
        std::invoke(std::forward<Body>(body));
        builder.pop_block();
    }
};

class ForBuilder {
private:
    Var<std::uint32_t> _begin;
    Var<std::uint32_t> _end;
    Expr<std::uint32_t> _step;
    SourceLocation _location;

public:
    ForBuilder(Expr<std::uint32_t> begin, Expr<std::uint32_t> end,
               Expr<std::uint32_t> step, SourceLocation location)
        : _begin{begin}, _end{end}, _step{step}, _location{std::move(location)} {}

    template<typename Body>
    void operator%(Body &&body) {
        auto &builder = _begin.builder();
        const auto local = builder.append_node(ir::Node{
            .kind = ir::NodeKind::local,
            .type = ir::type_of<std::uint32_t>(),
            .location = _location,
        });
        auto block = builder.create_block();
        builder.append_statement(ir::Statement{
            .kind = ir::StatementKind::for_,
            .operands = {local, _begin.node(), _end.node(), _step.node()},
            .body = block,
            .location = std::move(_location),
        });
        builder.push_block(block);
        std::invoke(std::forward<Body>(body), Var<std::uint32_t>{builder, local});
        builder.pop_block();
    }
};

template<typename T>
[[nodiscard]] Expr<std::uint32_t> as_u32(T &&value) {
    if constexpr (is_dsl_value_v<T>) {
        static_assert(std::same_as<dsl_value_type_t<T>, std::uint32_t>,
                      "$for bounds must be UInt expressions");
        return as_expr<std::uint32_t>(std::forward<T>(value));
    } else {
        return literal_expr<std::uint32_t>(static_cast<std::uint32_t>(value));
    }
}

template<typename End>
[[nodiscard]] ForBuilder make_for(SourceLocation location, End &&end) {
    return ForBuilder{literal_expr<std::uint32_t>(0u), as_u32(std::forward<End>(end)),
                      literal_expr<std::uint32_t>(1u), std::move(location)};
}

template<typename Begin, typename End>
[[nodiscard]] ForBuilder make_for(SourceLocation location, Begin &&begin, End &&end) {
    return ForBuilder{as_u32(std::forward<Begin>(begin)), as_u32(std::forward<End>(end)),
                      literal_expr<std::uint32_t>(1u), std::move(location)};
}

template<typename Begin, typename End, typename Step>
[[nodiscard]] ForBuilder make_for(SourceLocation location, Begin &&begin, End &&end,
                                  Step &&step) {
    return ForBuilder{as_u32(std::forward<Begin>(begin)), as_u32(std::forward<End>(end)),
                      as_u32(std::forward<Step>(step)), std::move(location)};
}

} // namespace detail

// Portable structured-control-flow builders. These are the canonical API used by
// the optional dollar-syntax macros below the surface, and remain valid on C++
// compilers that reject '$' in identifiers.
template<typename Body>
void if_(const Expr<bool> &condition, Body &&body,
         const std::source_location &where = std::source_location::current()) {
    (void)(detail::IfBuilder{condition, SourceLocation::current(where)} %
           std::forward<Body>(body));
}

template<typename ThenBody, typename ElseBody>
void if_else(const Expr<bool> &condition, ThenBody &&then_body, ElseBody &&else_body,
             const std::source_location &where = std::source_location::current()) {
    auto chain = detail::IfBuilder{condition, SourceLocation::current(where)} %
                 std::forward<ThenBody>(then_body);
    chain / std::forward<ElseBody>(else_body);
}

template<typename Predicate, typename Body>
    requires std::invocable<Predicate &>
void while_(Predicate &&predicate, Body &&body,
            const std::source_location &where = std::source_location::current()) {
    detail::WhileBuilder{std::forward<Predicate>(predicate), SourceLocation::current(where)} %
        std::forward<Body>(body);
}

template<typename Body>
void loop_(Body &&body,
           const std::source_location &where = std::source_location::current()) {
    detail::LoopBuilder{SourceLocation::current(where)} % std::forward<Body>(body);
}

template<typename End, typename Body>
void for_(End &&end, Body &&body,
          const std::source_location &where = std::source_location::current()) {
    detail::make_for(SourceLocation::current(where), std::forward<End>(end)) %
        std::forward<Body>(body);
}

template<typename Begin, typename End, typename Body>
void for_(Begin &&begin, End &&end, Body &&body,
          const std::source_location &where = std::source_location::current()) {
    detail::make_for(SourceLocation::current(where), std::forward<Begin>(begin),
                     std::forward<End>(end)) % std::forward<Body>(body);
}

template<typename Begin, typename End, typename Step, typename Body>
void for_(Begin &&begin, End &&end, Step &&step, Body &&body,
          const std::source_location &where = std::source_location::current()) {
    detail::make_for(SourceLocation::current(where), std::forward<Begin>(begin),
                     std::forward<End>(end), std::forward<Step>(step)) %
        std::forward<Body>(body);
}

inline void break_(const std::source_location &where = std::source_location::current()) {
    detail::FunctionBuilder::current().break_(SourceLocation::current(where));
}
inline void continue_(const std::source_location &where = std::source_location::current()) {
    detail::FunctionBuilder::current().continue_(SourceLocation::current(where));
}
inline void return_at(const SourceLocation &location) {
    detail::FunctionBuilder::current().return_(std::nullopt, location);
}
template<DslPrimitive T>
inline void return_at(const SourceLocation &location, const Expr<T> &value) {
    detail::FunctionBuilder::current().return_(value.node(), location);
}
template<DslPrimitive T>
inline void return_at(const SourceLocation &location, const Var<T> &value) {
    return_at(location, detail::as_expr<T>(value));
}
template<DslPrimitive T>
inline void return_at(const SourceLocation &location, T value) {
    return_at(location, detail::literal_expr<T>(value));
}
inline void return_(const std::source_location &where = std::source_location::current()) {
    return_at(SourceLocation::current(where));
}
template<DslPrimitive T>
inline void return_(const Expr<T> &value,
                    const std::source_location &where = std::source_location::current()) {
    return_at(SourceLocation::current(where), value);
}
template<DslPrimitive T>
inline void return_(const Var<T> &value,
                    const std::source_location &where = std::source_location::current()) {
    return_at(SourceLocation::current(where), value);
}
template<DslPrimitive T>
inline void return_(T value,
                    const std::source_location &where = std::source_location::current()) {
    return_at(SourceLocation::current(where), value);
}

} // namespace runes::dsl
