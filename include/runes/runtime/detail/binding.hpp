#pragma once

#include <concepts>
#include <type_traits>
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
namespace detail {

template <typename T> struct is_runtime_buffer : std::false_type {};

template <typename Parameter, typename Argument> struct binding_compatible : std::false_type {};

template <DslPrimitive T> struct is_runtime_buffer<Buffer<T>> : std::true_type {
    using element_type = T;
};

template <typename T, ir::Access A, typename U>
struct binding_compatible<dsl::BufferArg<T, A>, Buffer<U>> : std::bool_constant<std::same_as<T, U>> {};

template <typename T, ir::Access A, typename U>
struct binding_compatible<dsl::BufferArg<T, A>, ImmutableBuffer<U>>
    : std::bool_constant<std::same_as<T, U> && A == ir::Access::read> {};

template <typename T, ir::Access A, typename U>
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

} // namespace detail

} // namespace runes
