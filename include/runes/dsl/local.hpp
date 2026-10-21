#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <source_location>
#include <string>
#include <type_traits>
#include <utility>

#include <runes/dsl/detail/resource_argument.hpp>

namespace runes::dsl {

// The extent is chosen on the host while recording, never allocated dynamically
// on the device. All backends consume the same fixed-count private allocation.
template <DslPrimitive T> class PrivateArray {
  private:
    detail::FunctionBuilder *_builder;
    std::uint32_t _allocation;
    std::uint32_t _count;
    std::weak_ptr<const ir::Function> _context;

    [[nodiscard]] static std::uint32_t checked_count(std::size_t count) {
        if (count == 0u || count > std::numeric_limits<std::uint32_t>::max())
            throw detail::BuildFailure{
                Error{.code = ErrorCode::invalid_program, .message = "private array count must be in [1, UINT32_MAX]"}};
        return static_cast<std::uint32_t>(count);
    }

    [[nodiscard]] detail::FunctionBuilder &builder() const {
        auto *current = detail::FunctionBuilder::try_current();
        auto context = _context.lock();
        if (current != _builder || !context || !current || context.get() != current->function_ptr().get()) {
            throw detail::BuildFailure{Error{.code = ErrorCode::invalid_program,
                                             .message = "array belongs to a different or expired recording context"}};
        }
        return *current;
    }

  public:
    explicit PrivateArray(std::size_t count, std::string name = "local_array")
        : _builder{&detail::FunctionBuilder::current()},
          _allocation{_builder->add_private(ir::type_of<T>(), checked_count(count), std::move(name))},
          _count{static_cast<std::uint32_t>(count)}, _context{_builder->function_ptr()} {}

    [[nodiscard]] std::uint32_t size() const noexcept { return _count; }

    template <detail::ResourceIndexArgument I>
    [[nodiscard]] Value<T> read(I &&index, const std::source_location &where = std::source_location::current()) const {
        const auto location = SourceLocation::current(where);
        auto &owner = builder();
        auto offset = detail::resource_index(std::forward<I>(index), location);
        return detail::materialize<T>(owner, owner.private_read(_allocation, offset.node(), ir::type_of<T>(), location),
                                      location);
    }

    template <detail::ResourceIndexArgument I, typename V>
        requires(detail::is_value_v<V> || std::convertible_to<V, T>)
    void write(I &&index, V &&value, const std::source_location &where = std::source_location::current()) const {
        const auto location = SourceLocation::current(where);
        auto &owner = builder();
        auto offset = detail::resource_index(std::forward<I>(index), location);
        auto expression = detail::as_value<T>(std::forward<V>(value));
        owner.private_write(_allocation, offset.node(), expression.node(), location);
    }
};

template <DslPrimitive T, std::size_t N> class Array : public PrivateArray<T> {
    static_assert(N > 0u && N <= std::numeric_limits<std::uint32_t>::max(),
                  "Runes array count must be in [1, UINT32_MAX]");

  public:
    explicit Array(std::string name = "local_array") : PrivateArray<T>{N, std::move(name)} {}
};

} // namespace runes::dsl
