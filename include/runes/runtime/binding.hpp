#pragma once

#include <concepts>
#include <type_traits>
#include <runes/dsl/binding_group.hpp>
#include <runes/core/data_io.hpp>
#include <runes/runtime/buffer.hpp>
#include <runes/runtime/uniform.hpp>
#include <runes/runtime/texture.hpp>
#include <runes/runtime/sampler.hpp>

namespace runes {

namespace raytracing {
class Accel;
}
namespace dsl {
class AccelRef;
}

// Host fields can narrow the device-side permission without changing the
// lifetime of the underlying buffer. A plain Buffer<T> has read/write access.
template <DataType T, ResourceAccess Access> class BufferBinding {
    std::shared_ptr<rhi::BufferState> _state;

  public:
    BufferBinding() = default;
    BufferBinding(const Buffer<T> &buffer) : _state{buffer.state()} {}
    BufferBinding(const ImmutableBuffer<T> &buffer) requires(Access == ResourceAccess::read)
        : _state{buffer.state()} {}
    [[nodiscard]] rhi::ResourceBinding binding() const {
        return {.kind = ParameterKind::buffer, .buffer = _state};
    }
};
template <DataType T> using ReadBuffer = BufferBinding<T, ResourceAccess::read>;
template <DataType T> using WriteBuffer = BufferBinding<T, ResourceAccess::write>;

namespace dsl::detail {
template <DataType T> struct binding_proxy<Buffer<T>> {
    using type = BufferReadWrite<T>;
};
template <DataType T> struct binding_proxy<ImmutableBuffer<T>> {
    using type = BufferRead<T>;
};
template <DataType T, ResourceAccess Access> struct binding_proxy<BufferBinding<T, Access>> {
    using type = BufferArg<T, Access>;
};
template <DataType T> struct binding_proxy<UniformValue<T>> {
    using type = Uniform<T>;
};
template <typename T> struct binding_proxy<Texture2D<T>> {
    using type = TextureReadWrite<T>;
};
template <> struct binding_proxy<Sampler> {
    using type = SamplerRef;
};
template <> struct binding_proxy<raytracing::Accel> {
    using type = AccelRef;
};
} // namespace dsl::detail

namespace detail {

template <typename Parameter, typename Argument> struct binding_compatible : std::false_type {};

template <DataType T> struct binding_compatible<dsl::Value<T>, T> : std::true_type {};
template <RegisteredBindingGroup T> struct binding_compatible<BindingGroup<T>, T> : std::true_type {};
template <DataType T, ResourceAccess A>
struct binding_compatible<dsl::BufferArg<T, A>, BufferBinding<T, A>> : std::true_type {};

template <typename T, runes::ResourceAccess A, typename U>
struct binding_compatible<dsl::BufferArg<T, A>, Buffer<U>> : std::bool_constant<std::same_as<T, U>> {};

template <typename T, runes::ResourceAccess A, typename U>
struct binding_compatible<dsl::BufferArg<T, A>, ImmutableBuffer<U>>
    : std::bool_constant<std::same_as<T, U> && A == runes::ResourceAccess::read> {};

template <typename T, runes::ResourceAccess A, typename U>
struct binding_compatible<dsl::TextureArg<T, A>, Texture2D<U>> : std::bool_constant<std::same_as<T, U>> {};

template <> struct binding_compatible<dsl::SamplerRef, Sampler> : std::true_type {};

template <> struct binding_compatible<dsl::AccelRef, raytracing::Accel> : std::true_type {};

template <typename T, typename U>
struct binding_compatible<dsl::Uniform<T>, UniformValue<U>> : std::bool_constant<std::same_as<T, U>> {};

// A const host handle does not make device storage read-only. The shader's
// resource proxy Access is the device-side permission contract.
template <typename Parameter, typename Argument>
inline constexpr bool binding_compatible_v =
    binding_compatible<std::remove_cvref_t<Parameter>, std::remove_cvref_t<Argument>>::value;

template <typename T> [[nodiscard]] rhi::ResourceBinding bind_argument(const T &argument) {
    if constexpr (DataType<T>) {
        rhi::ResourceBinding result{.kind = ParameterKind::value, .value_type = type_of<T>()};
        result.value.resize(data_layout<T>().size);
        visit_data_words(argument, 0, [&](std::size_t offset, std::uint32_t word) {
            std::memcpy(result.value.data() + offset, &word, sizeof(word));
        });
        return result;
    } else {
        return argument.binding();
    }
}

template <typename T> consteval std::size_t argument_slots() {
    if constexpr (RegisteredBindingGroup<T>)
        return std::apply([](auto... field) { return (argument_slots<typename decltype(field)::value_type>() + ...); },
                          binding_group_traits<T>::members);
    else
        return 1;
}

template <typename T> void append_argument(std::vector<rhi::ResourceBinding> &bindings, const T &argument) {
    if constexpr (RegisteredBindingGroup<T>) {
        std::apply([&](auto... field) { (append_argument(bindings, argument.*field.pointer), ...); },
                   binding_group_traits<T>::members);
    } else {
        bindings.emplace_back(bind_argument(argument));
    }
}

template <typename... Args>
[[nodiscard]] std::vector<rhi::ResourceBinding> bind_arguments(const Args &...arguments) {
    std::vector<rhi::ResourceBinding> bindings;
    bindings.reserve((argument_slots<Args>() + ... + std::size_t{0}));
    (append_argument(bindings, arguments), ...);
    return bindings;
}

} // namespace detail

} // namespace runes
