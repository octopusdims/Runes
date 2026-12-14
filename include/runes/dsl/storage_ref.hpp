#pragma once

#include <runes/dsl/resource_argument.hpp>

namespace runes::dsl {
template <DataType T, typename Access> class StorageRef;

namespace detail {
template <typename Access> struct storage_handles {
    template <typename T> using Field = StorageRef<T, Access>;
};
template <DataType T, typename Access> struct storage_fields {
    Access access;
    std::uint32_t offset;
    template <auto Member> auto get() const {
        using Field = std::remove_cvref_t<decltype(std::declval<T>().*Member)>;
        constexpr auto field_offset = data_layout<T>().member_offset(member_index<T, Member>());
        return StorageRef<Field, Access>{access, offset + static_cast<std::uint32_t>(field_offset)};
    }
};

enum class StorageKind { buffer, uniform, private_array };
template <StorageKind Kind, runes::ResourceAccess Mode> class StorageAccess {
    Recorder *_builder;
    std::weak_ptr<const ast::Function> _context;
    std::uint32_t _slot;
    ast::ExprId _index;

    [[nodiscard]] Recorder &builder(const std::source_location &where) const {
        return require_recorder(_builder, _context,
                                "storage reference belongs to a different or expired recording context", where);
    }

  public:
    static constexpr bool readable = Mode != runes::ResourceAccess::write;
    static constexpr bool writable = Mode != runes::ResourceAccess::read;
    StorageAccess(Recorder &builder, std::uint32_t slot, ast::ExprId index = ast::invalid_expr)
        : _builder{&builder}, _context{builder.function_ptr()}, _slot{slot}, _index{index} {}

    template <DataType T>
    Value<T> read(std::uint32_t offset, const std::source_location &where) const
        requires(readable)
    {
        auto &b = builder(where);
        auto location = SourceLocation::current(where);
        const auto node = [&] {
            if constexpr (Kind == StorageKind::buffer)
                return b.buffer_read(_slot, _index, runes::type_of<T>(), location, offset);
            else if constexpr (Kind == StorageKind::uniform)
                return b.uniform_read(_slot, runes::type_of<T>(), location, offset);
            else
                return b.private_read(_slot, _index, runes::type_of<T>(), location, offset);
        }();
        return materialize<T>(b, node, std::move(location));
    }
    template <DataType T>
    void write(std::uint32_t offset, const Value<T> &value, const std::source_location &where) const
        requires(writable)
    {
        auto &b = builder(where);
        auto location = SourceLocation::current(where);
        if constexpr (Kind == StorageKind::buffer)
            b.buffer_write(_slot, _index, value.node(where), std::move(location), offset);
        else
            b.private_write(_slot, _index, value.node(where), std::move(location), offset);
    }
};
} // namespace detail

// A view of one record or field. Copying the view does not read storage;
// load() produces an immutable snapshot and store() touches only this field.
template <DataType T, typename Access>
class StorageRef : public detail::named_fields<T, detail::storage_handles<Access>::template Field> {
    Access _access;
    std::uint32_t _offset;

  public:
    using value_type = T;
    StorageRef(Access access, std::uint32_t offset = 0)
        : detail::named_fields<T, detail::storage_handles<Access>::template Field>{
              detail::storage_fields<T, Access>{access, offset}},
          _access{std::move(access)}, _offset{offset} {}
    template <auto Member>
    [[nodiscard]] auto get() const
        requires RegisteredStruct<T>
    {
        return detail::storage_fields<T, Access>{_access, _offset}.template get<Member>();
    }
    [[nodiscard]] Value<T> load(const std::source_location &where = std::source_location::current()) const
        requires(Access::readable)
    {
        return _access.template read<T>(_offset, where);
    }
    template <typename V>
        requires(Access::writable && detail::field_initializable<T, V>())
    void store(V &&value, const std::source_location &where = std::source_location::current()) const {
        _access.template write<T>(_offset, detail::as_value<T>(std::forward<V>(value)), where);
    }
    [[nodiscard]] auto operator[](std::size_t index) const
        requires(runes::detail::fixed_array<T>::value)
    {
        using Element = typename runes::detail::fixed_array<T>::element_type;
        if (index >= runes::detail::fixed_array<T>::size)
            throw detail::BuildFailure{
                Error{.code = ErrorCode::out_of_bounds, .message = "fixed-array field index is out of bounds"}};
        return StorageRef<Element, Access>{_access,
                                           _offset + static_cast<std::uint32_t>(data_layout<T>().member_offset(index))};
    }
};
template <DataType T, typename Access>
    requires Access::readable
[[nodiscard]] Value<T> snapshot(const StorageRef<T, Access> &ref,
                                const std::source_location &where = std::source_location::current()) {
    return ref.load(where);
}
template <DataType T, typename Access>
    requires Access::readable
[[nodiscard]] Var<T> clone(const StorageRef<T, Access> &ref,
                           const std::source_location &where = std::source_location::current()) {
    return Var<T>{ref.load(where), where};
}
template <auto Member, RegisteredStruct T, typename Access>
[[nodiscard]] auto field(const StorageRef<T, Access> &value) {
    return value.template get<Member>();
}
} // namespace runes::dsl
