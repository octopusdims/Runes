#pragma once

#include <cstddef>
#include <cstdint>
#include <source_location>
#include <string>
#include <type_traits>
#include <utility>

#include <runes/dsl/var.hpp>

namespace runes::dsl {

template<DslPrimitive T, std::size_t N>
class ThreadgroupArray {
private:
    detail::FunctionBuilder *_builder;
    std::uint32_t _allocation;

public:
    explicit ThreadgroupArray(std::string name = "shared")
        : _builder{&detail::FunctionBuilder::current()},
          _allocation{_builder->add_shared(ir::type_of<T>(), static_cast<std::uint32_t>(N),
                                           std::move(name))} {}

    [[nodiscard]] Var<T> read(
        const Expr<std::uint32_t> &index,
        const std::source_location &where = std::source_location::current()) const {
        if (&index.builder() != _builder) {
            throw detail::BuildFailure{Error{.code = ErrorCode::invalid_program,
                .message = "array belongs to a different recording context"}};
        }
        return detail::materialize<T>(*_builder, _builder->shared_read(_allocation, index.node(),
                                                        ir::type_of<T>(),
                                                        SourceLocation::current(where)));
    }

    template<typename V>
        requires(detail::is_dsl_value_v<V> || std::convertible_to<V, T>)
    void write(const Expr<std::uint32_t> &index, V &&value,
               const std::source_location &where = std::source_location::current()) const {
        if (&index.builder() != _builder) {
            throw detail::BuildFailure{Error{.code = ErrorCode::invalid_program,
                .message = "array belongs to a different recording context"}};
        }
        auto expression = detail::as_expr<T>(std::forward<V>(value));
        _builder->shared_write(_allocation, index.node(), expression.node(),
                               SourceLocation::current(where));
    }
};

inline void threadgroup_barrier(
    const std::source_location &where = std::source_location::current()) {
    detail::FunctionBuilder::current().barrier(SourceLocation::current(where));
}


} // namespace runes::dsl
