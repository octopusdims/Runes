#pragma once

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <source_location>
#include <type_traits>
#include <utility>
#include <runes/dsl/var.hpp>
#include <runes/dsl/detail/resource_argument.hpp>
#include <runes/dsl/storage_ref.hpp>

namespace runes::dsl {

template <typename T, ir::Access Access> class BufferArg {
  private:
    static_assert(ir::type_of<T>().scalar != ir::ScalarKind::bool_,
                  "bool buffer elements are not supported in Runes v0.1");
    detail::FunctionBuilder *_builder{nullptr};
    std::uint32_t _parameter{0};
    std::weak_ptr<const ir::Function> _context;

    friend struct detail::function_traits<void>;
    BufferArg(detail::FunctionBuilder &builder, std::uint32_t parameter) noexcept
        : _builder{&builder}, _parameter{parameter}, _context{builder.function_ptr()} {}

  public:
    using element_type = T;
    static constexpr ir::Access access = Access;

    BufferArg() = delete;

    [[nodiscard]] detail::FunctionBuilder &builder() const {
        auto *current = detail::FunctionBuilder::try_current();
        auto context = _context.lock();
        if (_builder == nullptr || current != _builder || !context || context.get() != current->function_ptr().get()) {
            throw detail::BuildFailure{Error{
                .code = ErrorCode::invalid_program,
                .message = "resource proxy belongs to a different or expired recording context",
            }};
        }
        return *_builder;
    }
    [[nodiscard]] std::uint32_t parameter() const {
        (void)builder();
        return _parameter;
    }
    [[nodiscard]] const BufferArg *operator->() const noexcept { return this; }

    template <detail::ResourceIndexArgument I>
    [[nodiscard]] auto at(I &&index, const std::source_location &where = std::source_location::current()) const {
        auto &owner = builder();
        auto value = detail::resource_index(std::forward<I>(index), SourceLocation::current(where));
        using View = detail::StorageAccess<detail::StorageKind::buffer, Access>;
        return StorageRef<T, View>{View{owner, _parameter, value.node()}};
    }
    template <detail::ResourceIndexArgument I> [[nodiscard]] auto operator[](I &&index) const {
        return at(std::forward<I>(index));
    }

    [[nodiscard]] Value<std::uint32_t> size(const std::source_location &where = std::source_location::current()) const {
        const auto location = SourceLocation::current(where);
        return detail::materialize<std::uint32_t>(builder(), builder().buffer_size(_parameter, location), location);
    }

    template <detail::ResourceIndexArgument I>
        requires(Access != ir::Access::write)
    [[nodiscard]] Value<T> read(I &&index, const std::source_location &where = std::source_location::current()) const {
        return at(std::forward<I>(index), where).load(where);
    }

    template <detail::ResourceIndexArgument I, typename V>
        requires(Access != ir::Access::read && (detail::is_value_v<V> || std::convertible_to<V, T>))
    void write(I &&index, V &&value, const std::source_location &where = std::source_location::current()) const {
        at(std::forward<I>(index), where).store(std::forward<V>(value), where);
    }

    template <detail::ResourceIndexArgument I, typename V>
        requires((std::same_as<T, std::uint32_t> || std::same_as<T, std::int32_t> || std::same_as<T, float>) &&
                 Access == ir::Access::read_write && (detail::is_value_v<V> || std::convertible_to<V, T>))
    [[nodiscard]] Value<T> atomic_fetch_add(I &&index, V &&value,
                                            const std::source_location &where = std::source_location::current()) const {
        const auto location = SourceLocation::current(where);
        auto &owner = builder();
        auto offset = detail::resource_index(std::forward<I>(index), location);
        auto expression = detail::as_value<T>(std::forward<V>(value));
        return detail::materialize<T>(
            owner, owner.atomic_fetch_add(_parameter, offset.node(), expression.node(), ir::type_of<T>(), location),
            location);
    }

  public:
    BufferArg(detail::FunctionBuilder &builder, std::uint32_t parameter, std::in_place_t) noexcept
        : _builder{&builder}, _parameter{parameter}, _context{builder.function_ptr()} {}
};

template <typename T> using BufferRead = BufferArg<T, ir::Access::read>;
template <typename T> using BufferWrite = BufferArg<T, ir::Access::write>;
template <typename T> using BufferReadWrite = BufferArg<T, ir::Access::read_write>;

template <DataType T> class Uniform {
  private:
    detail::FunctionBuilder *_builder{nullptr};
    std::uint32_t _parameter{0};
    std::weak_ptr<const ir::Function> _context;

  public:
    using element_type = T;
    static constexpr ir::Access access = ir::Access::read;

    Uniform() = delete;

    [[nodiscard]] detail::FunctionBuilder &builder() const {
        auto *current = detail::FunctionBuilder::try_current();
        auto context = _context.lock();
        if (_builder == nullptr || current != _builder || !context || context.get() != current->function_ptr().get()) {
            throw detail::BuildFailure{Error{
                .code = ErrorCode::invalid_program,
                .message = "resource proxy belongs to a different or expired recording context",
            }};
        }
        return *_builder;
    }
    [[nodiscard]] std::uint32_t parameter() const {
        (void)builder();
        return _parameter;
    }
    [[nodiscard]] const Uniform *operator->() const noexcept { return this; }

    Uniform(detail::FunctionBuilder &builder, std::uint32_t parameter, std::in_place_t) noexcept
        : _builder{&builder}, _parameter{parameter}, _context{builder.function_ptr()} {}

    [[nodiscard]] auto ref() const {
        using View = detail::StorageAccess<detail::StorageKind::uniform, ir::Access::read>;
        return StorageRef<T, View>{View{builder(), _parameter}};
    }

    [[nodiscard]] Value<T> value(const std::source_location &where = std::source_location::current()) const {
        return ref().load(where);
    }

    [[nodiscard]] operator Value<T>() const { return value(); }
};

} // namespace runes::dsl
