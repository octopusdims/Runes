#pragma once

#include <cstddef>
#include <cstdint>
#include <source_location>
#include <string>
#include <type_traits>
#include <utility>

#include <runes/dsl/detail/resource_argument.hpp>

namespace runes::dsl {

template<DslPrimitive T, std::size_t N>
class ThreadgroupArray {
private:
    detail::FunctionBuilder *_builder;
    std::uint32_t _allocation;
    std::weak_ptr<const ir::Function> _context;

    [[nodiscard]] detail::FunctionBuilder &builder() const {
        auto *current = detail::FunctionBuilder::try_current();
        auto context = _context.lock();
        if (current != _builder || !context || !current ||
            context.get() != current->function_ptr().get()) {
            throw detail::BuildFailure{Error{.code = ErrorCode::invalid_program,
                .message = "array belongs to a different or expired recording context"}};
        }
        return *current;
    }

public:
    explicit ThreadgroupArray(std::string name = "shared")
        : _builder{&detail::FunctionBuilder::current()},
          _allocation{_builder->add_shared(ir::type_of<T>(), static_cast<std::uint32_t>(N),
                                           std::move(name))}, _context{_builder->function_ptr()} {}

    template<detail::ResourceIndexArgument I>
    [[nodiscard]] Var<T> read(
        I &&index,
        const std::source_location &where = std::source_location::current()) const {
        const auto location = SourceLocation::current(where);
        auto &owner = builder();
        auto offset = detail::resource_index(std::forward<I>(index), location);
        return detail::materialize<T>(owner,
            owner.shared_read(_allocation, offset.node(), ir::type_of<T>(), location), location);
    }

    template<detail::ResourceIndexArgument I, typename V>
        requires(detail::is_dsl_value_v<V> || std::convertible_to<V, T>)
    void write(I &&index, V &&value,
               const std::source_location &where = std::source_location::current()) const {
        const auto location = SourceLocation::current(where);
        auto &owner = builder();
        auto offset = detail::resource_index(std::forward<I>(index), location);
        auto expression = detail::as_expr<T>(std::forward<V>(value));
        owner.shared_write(_allocation, offset.node(), expression.node(), location);
    }

};

inline void threadgroup_barrier(
    const std::source_location &where = std::source_location::current()) {
    detail::FunctionBuilder::current().barrier(SourceLocation::current(where));
}


} // namespace runes::dsl
