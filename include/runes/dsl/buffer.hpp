#pragma once

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <source_location>
#include <type_traits>
#include <utility>
#include <runes/dsl/var.hpp>
#include <runes/dsl/resource_argument.hpp>
#include <runes/dsl/storage_ref.hpp>
#include <runes/dsl/stmt.hpp>

namespace runes::dsl {

namespace detail {
// MSVC 19.44 rejects default arguments on operator[]. Capture the caller's
// location in the implicit conversion of the index instead.
struct BufferIndex {
    Value<std::uint32_t> value;
    std::source_location where;

    template <ResourceIndexArgument I>
    BufferIndex(I &&index, std::source_location location = std::source_location::current())
        : value{resource_index(std::forward<I>(index), SourceLocation::current(location))}, where{location} {}
};
} // namespace detail

template <typename T, runes::ResourceAccess Access> class BufferArg {
  private:
    static_assert(runes::type_of<T>().scalar != runes::ScalarKind::bool_,
                  "bool buffer elements are not supported in Runes v0.1");
    detail::Recorder *_builder{nullptr};
    std::uint32_t _parameter{0};
    std::weak_ptr<const ast::Function> _context;

  public:
    using element_type = T;
    static constexpr runes::ResourceAccess access = Access;

    BufferArg() = delete;

    [[nodiscard]] detail::Recorder &builder(const std::source_location &where = std::source_location::current()) const {
        return detail::require_recorder(_builder, _context,
                                        "resource proxy belongs to a different or expired recording context", where);
    }
    [[nodiscard]] std::uint32_t parameter() const {
        (void)builder();
        return _parameter;
    }
    [[nodiscard]] const BufferArg *operator->() const noexcept { return this; }

    [[nodiscard]] auto operator[](detail::BufferIndex index) const {
        using View = detail::StorageAccess<detail::StorageKind::buffer, Access>;
        return StorageRef<T, View>{View{builder(index.where), _parameter, index.value.node(index.where)}};
    }
    template <detail::ResourceIndexArgument I>
    [[nodiscard]] auto at(I &&index, const std::source_location &where = std::source_location::current()) const {
        return (*this)[detail::BufferIndex{std::forward<I>(index), where}];
    }
#if defined(__cpp_multidimensional_subscript)
    template <detail::ResourceIndexArgument I>
    [[nodiscard]] auto operator[](I &&index, const std::source_location &where) const {
        return at(std::forward<I>(index), where);
    }
#endif

    [[nodiscard]] Value<std::uint32_t> size(const std::source_location &where = std::source_location::current()) const {
        const auto location = SourceLocation::current(where);
        auto &owner = builder(where);
        return detail::materialize<std::uint32_t>(owner, owner.buffer_size(_parameter, location), location);
    }

    template <detail::ResourceIndexArgument I>
        requires detail::UseBufferReadOrReadWrite<Access>
    [[nodiscard]] Value<T> read(I &&index, const std::source_location &where = std::source_location::current()) const {
        return at(std::forward<I>(index), where).load(where);
    }

    template <detail::ResourceIndexArgument I, detail::ResourceValueArgument<T> F>
        requires detail::UseBufferReadOrReadWrite<Access>
    [[nodiscard]] Value<T> read_or(I &&index, F &&fallback,
                                   const std::source_location &where = std::source_location::current()) const {
        const auto i = detail::resource_index(std::forward<I>(index), SourceLocation::current(where));
        const auto otherwise = detail::as_value<T>(std::forward<F>(fallback));
        return if_value(i < size(where), [&] { return read(i, where); }, [&] { return otherwise; }, where);
    }

    template <detail::ResourceIndexArgument I, typename V>
        requires detail::UseBufferWriteOrReadWrite<Access> && detail::UseMatchingElementTypeOrExplicitCast<T, V>
    void write(I &&index, V &&value, const std::source_location &where = std::source_location::current()) const {
        at(std::forward<I>(index), where).store(std::forward<V>(value), where);
    }

    template <detail::ResourceIndexArgument I, typename V>
        requires((std::same_as<T, std::uint32_t> || std::same_as<T, std::int32_t> || std::same_as<T, float>) &&
                 Access == runes::ResourceAccess::read_write && detail::field_initializable<T, V>())
    [[nodiscard]] Value<T> atomic_fetch_add(I &&index, V &&value,
                                            const std::source_location &where = std::source_location::current()) const {
        const auto location = SourceLocation::current(where);
        auto &owner = builder(where);
        auto offset = detail::resource_index(std::forward<I>(index), location);
        auto expression = detail::as_value<T>(std::forward<V>(value));
        return detail::materialize<T>(
            owner, owner.atomic_fetch_add(_parameter, offset.node(where), expression.node(where), runes::type_of<T>(), location),
            location);
    }

  public:
    BufferArg(detail::Recorder &builder, std::uint32_t parameter, std::in_place_t) noexcept
        : _builder{&builder}, _parameter{parameter}, _context{builder.function_ptr()} {}
};

template <typename T> using BufferRead = BufferArg<T, runes::ResourceAccess::read>;
template <typename T> using BufferWrite = BufferArg<T, runes::ResourceAccess::write>;
template <typename T> using BufferReadWrite = BufferArg<T, runes::ResourceAccess::read_write>;

template <DataType T> class Uniform {
  private:
    detail::Recorder *_builder{nullptr};
    std::uint32_t _parameter{0};
    std::weak_ptr<const ast::Function> _context;

  public:
    using element_type = T;
    static constexpr runes::ResourceAccess access = runes::ResourceAccess::read;

    Uniform() = delete;

    [[nodiscard]] detail::Recorder &builder(const std::source_location &where = std::source_location::current()) const {
        return detail::require_recorder(_builder, _context,
                                        "resource proxy belongs to a different or expired recording context", where);
    }
    [[nodiscard]] std::uint32_t parameter() const {
        (void)builder();
        return _parameter;
    }
    [[nodiscard]] const Uniform *operator->() const noexcept { return this; }

    Uniform(detail::Recorder &builder, std::uint32_t parameter, std::in_place_t) noexcept
        : _builder{&builder}, _parameter{parameter}, _context{builder.function_ptr()} {}

    [[nodiscard]] auto ref(const std::source_location &where = std::source_location::current()) const {
        using View = detail::StorageAccess<detail::StorageKind::uniform, runes::ResourceAccess::read>;
        return StorageRef<T, View>{View{builder(where), _parameter}};
    }

    [[nodiscard]] Value<T> value(const std::source_location &where = std::source_location::current()) const {
        return ref(where).load(where);
    }

    [[nodiscard]] operator Value<T>() const { return value(); }
};

} // namespace runes::dsl
