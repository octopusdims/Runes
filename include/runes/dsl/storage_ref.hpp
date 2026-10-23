#pragma once

#include <runes/dsl/detail/resource_argument.hpp>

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
template <StorageKind Kind, ir::Access Mode> class StorageAccess {
    FunctionBuilder *_builder;
    std::weak_ptr<const ir::Function> _context;
    std::uint32_t _slot;
    ir::NodeId _index;

    [[nodiscard]] FunctionBuilder &builder() const {
        const auto current = FunctionBuilder::try_current();
        const auto context = _context.lock();
        if (!current || current != _builder || !context || context.get() != current->function_ptr().get())
            throw BuildFailure{
                Error{.code = ErrorCode::invalid_program,
                      .message = "storage reference belongs to a different or expired recording context"}};
        return *current;
    }

  public:
    static constexpr bool readable = Mode != ir::Access::write;
    static constexpr bool writable = Mode != ir::Access::read;
    StorageAccess(FunctionBuilder &builder, std::uint32_t slot, ir::NodeId index = ir::invalid_node)
        : _builder{&builder}, _context{builder.function_ptr()}, _slot{slot}, _index{index} {}

    template <DataType T>
    Value<T> read(std::uint32_t offset, SourceLocation location) const
        requires(readable)
    {
        auto &b = builder();
        const auto node = [&] {
            if constexpr (Kind == StorageKind::buffer)
                return b.buffer_read(_slot, _index, ir::type_of<T>(), location, offset);
            else if constexpr (Kind == StorageKind::uniform)
                return b.uniform_read(_slot, ir::type_of<T>(), location, offset);
            else
                return b.private_read(_slot, _index, ir::type_of<T>(), location, offset);
        }();
        return materialize<T>(b, node, std::move(location));
    }
    template <DataType T>
    void write(std::uint32_t offset, const Value<T> &value, SourceLocation location) const
        requires(writable)
    {
        auto &b = builder();
        if constexpr (Kind == StorageKind::buffer)
            b.buffer_write(_slot, _index, value.node(), std::move(location), offset);
        else
            b.private_write(_slot, _index, value.node(), std::move(location), offset);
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
        return _access.template read<T>(_offset, SourceLocation::current(where));
    }
    template <typename V>
        requires(Access::writable && detail::field_initializable<T, V>())
    void store(V &&value, const std::source_location &where = std::source_location::current()) const {
        _access.template write<T>(_offset, detail::as_value<T>(std::forward<V>(value)), SourceLocation::current(where));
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
template <auto Member, RegisteredStruct T, typename Access>
[[nodiscard]] auto field(const StorageRef<T, Access> &value) {
    return value.template get<Member>();
}
} // namespace runes::dsl
