#pragma once

#include <functional>
#include <optional>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>

#include <runes/dsl/buffer.hpp>
#include <runes/dsl/binding_group.hpp>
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

template <typename Arg> [[nodiscard]] Arg make_placeholder(Recorder &builder, std::string name = {}) {
    using A = std::remove_cvref_t<Arg>;
    const auto index = static_cast<std::uint32_t>(builder.function().parameters.size());
    if (name.empty()) name = "arg" + std::to_string(index);
    if constexpr (is_binding_group<A>::value) {
        return A{std::in_place, [&]<typename Proxy>(const char *field) {
                     return make_placeholder<Proxy>(builder, name + "." + field);
                 }};
    } else if constexpr (is_value_v<A>) {
        using T = dsl_value_type_t<A>;
        constexpr auto type = runes::type_of<T>();
        builder.add_parameter({.name = std::move(name), .kind = ParameterKind::value, .element_type = type});
        return materialize<T>(builder, builder.uniform_read(index, type, {}));
    } else {
        Parameter parameter{.name = std::move(name), .access = ResourceAccess::read};
        if constexpr (is_buffer_arg<A>::value || is_uniform_arg<A>::value || is_texture_arg<A>::value) {
            parameter.kind = is_buffer_arg<A>::value    ? ParameterKind::buffer
                             : is_uniform_arg<A>::value ? ParameterKind::uniform
                                                        : ParameterKind::texture;
            parameter.element_type = runes::type_of<typename A::element_type>();
            parameter.access = A::access;
        } else if constexpr (std::same_as<A, AccelRef>) {
            parameter.kind = ParameterKind::acceleration_structure;
        } else if constexpr (std::same_as<A, SamplerRef>) {
            parameter.kind = ParameterKind::sampler;
        } else {
            static_assert(std::is_void_v<A>, "kernel parameters require a Value<T>, binding group, or resource proxy");
        }
        builder.add_parameter(std::move(parameter));
        return A{builder, index, std::in_place};
    }
}

template <typename... Args> auto make_placeholders(Recorder &builder) {
    // Each argument may append several parameters. Explicit sequencing also
    // handles compilers that evaluate tuple constructor arguments in reverse.
    std::tuple<std::optional<Args>...> arguments;
    return [&]<std::size_t... I>(std::index_sequence<I...>) {
        (std::get<I>(arguments).emplace(make_placeholder<Args>(builder)), ...);
        return std::tuple<Args...>{std::move(*std::get<I>(arguments))...};
    }(std::index_sequence_for<Args...>{});
}

template <typename Definition, typename Tuple, std::size_t... I>
void invoke_kernel(Definition &definition, Recorder &builder, std::index_sequence<I...>) {
    std::apply(definition, make_placeholders<std::tuple_element_t<I, Tuple>...>(builder));
}

} // namespace detail

} // namespace runes::dsl
