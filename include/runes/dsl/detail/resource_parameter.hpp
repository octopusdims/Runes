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
template <typename T, ir::Access A> struct is_buffer_arg<BufferArg<T, A>> : std::true_type {};

template <typename T> struct is_texture_arg : std::false_type {};
template <typename T, ir::Access A> struct is_texture_arg<TextureArg<T, A>> : std::true_type {};

template <typename T> struct is_uniform_arg : std::false_type {};
template <DslPrimitive T> struct is_uniform_arg<Uniform<T>> : std::true_type {};

template <typename Arg> [[nodiscard]] Arg make_placeholder(FunctionBuilder &builder, std::uint32_t index) {
    using A = std::remove_cvref_t<Arg>;
    if constexpr (is_buffer_arg<A>::value) {
        using T = typename A::element_type;
        builder.function().parameters.emplace_back(ir::Parameter{
            .name = "arg" + std::to_string(index),
            .kind = ir::ParameterKind::buffer,
            .element_type = ir::type_of<T>(),
            .access = A::access,
        });
        return A{builder, index, std::in_place};
    } else if constexpr (is_uniform_arg<A>::value) {
        using T = typename A::element_type;
        builder.function().parameters.emplace_back(ir::Parameter{
            .name = "arg" + std::to_string(index),
            .kind = ir::ParameterKind::uniform,
            .element_type = ir::type_of<T>(),
            .access = ir::Access::read,
        });
        return A{builder, index, std::in_place};
    } else if constexpr (is_texture_arg<A>::value) {
        using T = typename A::element_type;
        builder.function().parameters.emplace_back(ir::Parameter{
            .name = "arg" + std::to_string(index),
            .kind = ir::ParameterKind::texture,
            .element_type = ir::type_of<T>(),
            .access = A::access,
        });
        return A{builder, index, std::in_place};
    } else if constexpr (std::same_as<A, AccelRef>) {
        builder.function().parameters.emplace_back(ir::Parameter{.name = "arg" + std::to_string(index),
                                                                 .kind = ir::ParameterKind::acceleration_structure,
                                                                 .element_type = {},
                                                                 .access = ir::Access::read});
        return A{builder, index, std::in_place};
    } else if constexpr (std::same_as<A, SamplerRef>) {
        builder.function().parameters.emplace_back(ir::Parameter{
            .name = "arg" + std::to_string(index),
            .kind = ir::ParameterKind::sampler,
            .element_type = {},
            .access = ir::Access::read,
        });
        return A{builder, index, std::in_place};
    } else {
        static_assert(std::is_void_v<A>, "kernel parameters must be Runes resource proxy types");
    }
}

template <typename Definition, typename Tuple, std::size_t... I>
void invoke_kernel(Definition &definition, FunctionBuilder &builder, std::index_sequence<I...>) {
    // Braced initialization fixes parameter recording order across C++ compilers.
    auto arguments = std::tuple<std::tuple_element_t<I, Tuple>...>{
        make_placeholder<std::tuple_element_t<I, Tuple>>(builder, static_cast<std::uint32_t>(I))...};
    std::apply(definition, std::move(arguments));
}

} // namespace detail

} // namespace runes::dsl
