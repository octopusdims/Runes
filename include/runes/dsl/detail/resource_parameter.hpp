#pragma once

#include <functional>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>

#include <runes/dsl/buffer.hpp>
#include <runes/dsl/texture.hpp>
#include <runes/raytracing/trace.hpp>

namespace runes::dsl {

namespace detail {

template <typename T> struct is_buffer_arg : std::false_type {};
template <typename T, runes::ResourceAccess A> struct is_buffer_arg<BufferArg<T, A>> : std::true_type {};

template <typename T> struct is_texture_arg : std::false_type {};
template <typename T, runes::ResourceAccess A> struct is_texture_arg<TextureArg<T, A>> : std::true_type {};

template <typename T> struct is_uniform_arg : std::false_type {};
template <DataType T> struct is_uniform_arg<Uniform<T>> : std::true_type {};

template <typename Arg> [[nodiscard]] Arg make_placeholder(RecordingContext &builder, std::uint32_t index) {
    using A = std::remove_cvref_t<Arg>;
    runes::Parameter parameter{.name = "arg" + std::to_string(index), .access = runes::ResourceAccess::read};
    if constexpr (is_buffer_arg<A>::value || is_uniform_arg<A>::value || is_texture_arg<A>::value) {
        parameter.kind = is_buffer_arg<A>::value    ? runes::ParameterKind::buffer
                         : is_uniform_arg<A>::value ? runes::ParameterKind::uniform
                                                    : runes::ParameterKind::texture;
        parameter.element_type = runes::type_of<typename A::element_type>();
        parameter.access = A::access;
    } else if constexpr (std::same_as<A, AccelRef>) {
        parameter.kind = runes::ParameterKind::acceleration_structure;
    } else if constexpr (std::same_as<A, SamplerRef>) {
        parameter.kind = runes::ParameterKind::sampler;
    } else {
        static_assert(std::is_void_v<A>, "kernel parameters must be Runes resource proxy types");
    }
    builder.function().parameters.emplace_back(std::move(parameter));
    return A{builder, index, std::in_place};
}

template <typename Definition, typename Tuple, std::size_t... I>
void invoke_kernel(Definition &definition, RecordingContext &builder, std::index_sequence<I...>) {
    // Braced initialization fixes parameter recording order across C++ compilers.
    auto arguments = std::tuple<std::tuple_element_t<I, Tuple>...>{
        make_placeholder<std::tuple_element_t<I, Tuple>>(builder, static_cast<std::uint32_t>(I))...};
    std::apply(definition, std::move(arguments));
}

} // namespace detail

} // namespace runes::dsl
