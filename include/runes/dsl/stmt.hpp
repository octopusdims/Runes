#pragma once

#include <cstdint>
#include <functional>
#include <source_location>
#include <utility>

#include <runes/dsl/operators.hpp>
#include <runes/dsl/resource_argument.hpp>

namespace runes::dsl {

namespace detail {

// Evaluate inside the predicate body. In particular a Var<bool> must be read
// in the loop block, never copied as a C++ variable handle.
template <Predicate T>
[[nodiscard]] Bool predicate_value(const T &condition,
                                   const std::source_location &where = std::source_location::current()) {
    if constexpr (is_var_v<T>)
        return condition.load(where);
    else
        return condition;
}

class IfChain;

class IfBuilder {
  private:
    Value<bool> _condition;
    SourceLocation _location;

  public:
    IfBuilder(Value<bool> condition, SourceLocation location) : _condition{condition}, _location{std::move(location)} {}

    template <typename Body> IfChain operator%(Body &&body);
};

class ElseIfBuilder;

struct ElseIfCondition {
    std::function<Bool()> evaluate;
    SourceLocation location;
};

class IfChain {
  private:
    Recorder *_builder;
    ast::BlockId _parent;
    std::size_t _statement;

    friend class ElseIfBuilder;

  public:
    IfChain(Recorder &builder, ast::BlockId parent, std::size_t statement)
        : _builder{&builder}, _parent{parent}, _statement{statement} {}

    template <typename Body> void operator/(Body &&body) {
        auto block = _builder->create_block();
        _builder->set_else(_parent, _statement, block);
        _builder->push_block(block);
        std::invoke(std::forward<Body>(body));
        _builder->pop_block();
    }

    ElseIfBuilder operator*(ElseIfCondition condition);
};

class ElseIfBuilder {
  private:
    IfChain _chain;
    ElseIfCondition _condition;

  public:
    ElseIfBuilder(IfChain chain, ElseIfCondition condition)
        : _chain{std::move(chain)}, _condition{std::move(condition)} {}

    template <typename Body> IfChain operator%(Body &&body);
};

template <typename Body> IfChain IfBuilder::operator%(Body &&body) {
    auto &builder = _condition.builder();
    const auto parent = builder.current_block();
    const auto body_block = builder.create_block();
    const auto statement_index = builder.function().block(parent).statements.size();
    builder.append_statement(ast::Statement{
        .kind = ast::StatementKind::if_,
        .operands = {_condition.node(), ast::invalid_expr, ast::invalid_expr, ast::invalid_expr},
        .body = body_block,
        .location = std::move(_location),
    });
    builder.push_block(body_block);
    std::invoke(std::forward<Body>(body));
    builder.pop_block();
    return IfChain{builder, parent, statement_index};
}

inline ElseIfBuilder IfChain::operator*(ElseIfCondition condition) {
    return ElseIfBuilder{*this, std::move(condition)};
}

template <typename Body> IfChain ElseIfBuilder::operator%(Body &&body) {
    auto &builder = Recorder::current();
    _chain.operator/([&] {
        IfBuilder nested{_condition.evaluate(), _condition.location};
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

template <typename Predicate> class WhileBuilder {
  private:
    Predicate _predicate;
    SourceLocation _location;

  public:
    WhileBuilder(Predicate predicate, SourceLocation location)
        : _predicate{std::move(predicate)}, _location{std::move(location)} {
        static_assert(std::invocable<Predicate &>, "while_ requires a zero-argument predicate lambda");
    }

    template <typename Body> void operator%(Body &&body) {
        auto &builder = Recorder::current();
        auto block = builder.create_block();
        builder.append_statement(ast::Statement{
            .kind = ast::StatementKind::loop,
            .body = block,
            .location = _location,
        });
        builder.push_block(block);
        // Record the predicate once inside the loop: every device iteration,
        // including a continue, executes its statements before testing the result.
        decltype(auto) condition = std::invoke(_predicate);
        static_assert(is_dsl_value_v<decltype(condition)> && std::same_as<dsl_value_type_t<decltype(condition)>, bool>,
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

    template <typename Body> void operator%(Body &&body) {
        auto &builder = Recorder::current();
        auto block = builder.create_block();
        builder.append_statement(
            ast::Statement{.kind = ast::StatementKind::loop, .body = block, .location = std::move(_location)});
        builder.push_block(block);
        std::invoke(std::forward<Body>(body));
        builder.pop_block();
    }
};

class ForBuilder {
  private:
    Value<std::uint32_t> _begin;
    Value<std::uint32_t> _end;
    Value<std::uint32_t> _step;
    SourceLocation _location;

  public:
    ForBuilder(Value<std::uint32_t> begin, Value<std::uint32_t> end, Value<std::uint32_t> step, SourceLocation location)
        : _begin{begin}, _end{end}, _step{step}, _location{std::move(location)} {}

    template <typename Body> void operator%(Body &&body) {
        auto &builder = _begin.builder();
        const auto local = builder.append_node(ast::Expression{
            .kind = ast::ExpressionKind::local,
            .type = runes::type_of<std::uint32_t>(),
            .location = _location,
        });
        auto block = builder.create_block();
        builder.append_statement(ast::Statement{
            .kind = ast::StatementKind::for_,
            .operands = {local, _begin.node(), _end.node(), _step.node()},
            .body = block,
            .location = _location,
        });
        builder.push_block(block);
        // One immutable induction snapshot per device iteration; consumers
        // cannot mutate the loop counter through the callback argument.
        std::invoke(std::forward<Body>(body), materialize<std::uint32_t>(builder, local, _location));
        builder.pop_block();
    }
};

template <ResourceIndexArgument Begin, ResourceIndexArgument End, ResourceIndexArgument Step>
[[nodiscard]] ForBuilder make_for(SourceLocation location, Begin &&begin, End &&end, Step &&step) {
    const auto first = checked_index(std::forward<Begin>(begin), location, true);
    const auto limit = checked_index(std::forward<End>(end), location, true);
    const auto stride = checked_index(std::forward<Step>(step), location, true);
    return ForBuilder{first, limit, stride, std::move(location)};
}

template <ResourceIndexArgument Begin, ResourceIndexArgument End>
[[nodiscard]] ForBuilder make_for(SourceLocation location, Begin &&begin, End &&end) {
    return make_for(std::move(location), std::forward<Begin>(begin), std::forward<End>(end), 1u);
}

template <ResourceIndexArgument End> [[nodiscard]] ForBuilder make_for(SourceLocation location, End &&end) {
    return make_for(std::move(location), 0u, std::forward<End>(end), 1u);
}

template <typename F>
concept ValueBranch = std::invocable<F &> && !std::is_reference_v<std::invoke_result_t<F &>> &&
                      (is_value_v<std::invoke_result_t<F &>> || DataType<std::remove_cv_t<std::invoke_result_t<F &>>>);
template <typename F> using branch_value_t = operand_t<std::invoke_result_t<F &>>;

} // namespace detail

// Portable structured-control-flow builders. These are the canonical API used by
// the optional dollar-syntax macros below the surface, and remain valid on C++
// compilers that reject '$' in identifiers.
template <typename Body>
void if_(const Value<bool> &condition, Body &&body,
         const std::source_location &where = std::source_location::current()) {
    (void)(detail::IfBuilder{condition, SourceLocation::current(where)} % std::forward<Body>(body));
}

template <typename ThenBody, typename ElseBody>
void if_else(const Value<bool> &condition, ThenBody &&then_body, ElseBody &&else_body,
             const std::source_location &where = std::source_location::current()) {
    auto chain = detail::IfBuilder{condition, SourceLocation::current(where)} % std::forward<ThenBody>(then_body);
    chain / std::forward<ElseBody>(else_body);
}

// Record both bodies, but evaluate only the selected device path. Keep the
// merge local private so callers always receive an immutable result.
template <detail::Predicate P, detail::ValueBranch Then, detail::ValueBranch Else>
    requires std::same_as<detail::branch_value_t<Then>, detail::branch_value_t<Else>>
[[nodiscard]] auto if_value(const P &condition, Then &&yes, Else &&no,
                            const std::source_location &where = std::source_location::current()) {
    const auto test = detail::predicate_value(condition, where);
    Var<detail::branch_value_t<Then>> result{where};
    if_else(test, [&] { result.store(std::invoke(yes), where); },
            [&] { result.store(std::invoke(no), where); }, where);
    return result.load(where);
}

// Both candidates are evaluated and snapshotted before the branch. For
// conditional reads or side effects, use if_else instead.
template <detail::Predicate P, typename Y, typename N>
    requires std::same_as<detail::operand_t<Y>, detail::operand_t<N>> && DslPrimitive<detail::operand_t<Y>> &&
             (!is_float_matrix_v<detail::operand_t<Y>>)
[[nodiscard]] auto select(const P &condition, Y &&yes, N &&no,
                          const std::source_location &where = std::source_location::current()) {
    using T = detail::operand_t<Y>;
    const auto test = detail::predicate_value(condition, where);
    const auto on_true = detail::as_value<T>(std::forward<Y>(yes));
    const auto on_false = detail::as_value<T>(std::forward<N>(no));
    Var<T> result{on_false, where};
    if_(test, [&] { result.store(on_true, where); }, where);
    return result.load(where);
}

template <typename Predicate, typename Body>
    requires std::invocable<Predicate &>
void while_(Predicate &&predicate, Body &&body, const std::source_location &where = std::source_location::current()) {
    detail::WhileBuilder{std::forward<Predicate>(predicate), SourceLocation::current(where)} % std::forward<Body>(body);
}

template <typename Body> void loop_(Body &&body, const std::source_location &where = std::source_location::current()) {
    detail::LoopBuilder{SourceLocation::current(where)} % std::forward<Body>(body);
}

template <detail::ResourceIndexArgument End, typename Body>
void for_(End &&end, Body &&body, const std::source_location &where = std::source_location::current()) {
    detail::make_for(SourceLocation::current(where), std::forward<End>(end)) % std::forward<Body>(body);
}

template <detail::ResourceIndexArgument Begin, detail::ResourceIndexArgument End, typename Body>
void for_(Begin &&begin, End &&end, Body &&body, const std::source_location &where = std::source_location::current()) {
    detail::make_for(SourceLocation::current(where), std::forward<Begin>(begin), std::forward<End>(end)) %
        std::forward<Body>(body);
}

template <detail::ResourceIndexArgument Begin, detail::ResourceIndexArgument End,
          detail::ResourceIndexArgument Step, typename Body>
void for_(Begin &&begin, End &&end, Step &&step, Body &&body,
          const std::source_location &where = std::source_location::current()) {
    detail::make_for(SourceLocation::current(where), std::forward<Begin>(begin), std::forward<End>(end),
                     std::forward<Step>(step)) %
        std::forward<Body>(body);
}

inline void break_(const std::source_location &where = std::source_location::current()) {
    detail::Recorder::current().break_(SourceLocation::current(where));
}
inline void continue_(const std::source_location &where = std::source_location::current()) {
    detail::Recorder::current().continue_(SourceLocation::current(where));
}
inline void return_at(const SourceLocation &location) { detail::Recorder::current().return_(std::nullopt, location); }
template <DataType T> inline void return_at(const SourceLocation &location, const Value<T> &value) {
    detail::Recorder::current().return_(value.node(), location);
}

template <DataType T> inline void return_at(const SourceLocation &location, const Var<T> &value) {
    return_at(location, value.load());
}
template <DataType T> inline void return_at(const SourceLocation &location, const T &value) {
    return_at(location, detail::literal_value<T>(value));
}
inline void return_(const std::source_location &where = std::source_location::current()) {
    return_at(SourceLocation::current(where));
}
template <DataType T>
inline void return_(const Value<T> &value, const std::source_location &where = std::source_location::current()) {
    return_at(SourceLocation::current(where), value);
}

template <DataType T>
inline void return_(const Var<T> &value, const std::source_location &where = std::source_location::current()) {
    return_at(SourceLocation::current(where), value);
}
template <DataType T>
inline void return_(const T &value, const std::source_location &where = std::source_location::current()) {
    return_at(SourceLocation::current(where), value);
}

} // namespace runes::dsl
