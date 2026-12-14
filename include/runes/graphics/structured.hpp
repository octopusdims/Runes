#pragma once

#include <runes/graphics/raster_shader.hpp>
#include <runes/graphics/vertex_attribute.hpp>
#include <runes/struct.hpp>

namespace runes::graphics {
namespace detail {

template <RegisteredStruct T, std::size_t I> consteval auto stage_name() {
    constexpr auto name = std::get<I>(struct_traits<T>::members).name;
    char text[name.size() + 1]{};
    std::copy(name.begin(), name.end(), text);
    return FixedString{text};
}

template <RegisteredStruct T, std::size_t... I> struct StageRecord {
    template <std::size_t N>
    using Field = typename std::tuple_element_t<N, decltype(struct_traits<T>::members)>::value_type;
    static_assert((DslPrimitive<Field<I>> && ...),
                  "Raster records require flat primitive fields. Nested records and arrays are unsupported");

    using Attributes = StageIO<Attribute<stage_name<T, I>(), Field<I>, I>...>;
    using Inputs = StageIO<Varying<stage_name<T, I>(), Field<I>, I>...>;
    using Outputs = StageIO<Position, Varying<stage_name<T, I>(), Field<I>, I>...>;
    static constexpr bool has_position = ((stage_name<T, I>().view() == "position") || ...);

    static VertexLayout layout() {
        // Vertex buffers upload the original host bytes, including padding.
        VertexLayout result{sizeof(T)};
        (result.attribute<Field<I>>(I, struct_traits<T>::host_offsets[I]), ...);
        return result;
    }
};

template <RegisteredStruct T> using Record = decltype([]<std::size_t... I>(std::index_sequence<I...>) {
    return StageRecord<T, I...>{};
}(std::make_index_sequence<std::tuple_size_v<decltype(struct_traits<T>::members)>>{}));

template <RegisteredStruct T, typename Input> struct InputFactory {
    Input input;
    std::source_location where;

    template <auto Member> auto get() const {
        return input.template get<member_index<T, Member>()>(where);
    }
};

template <RegisteredStruct T> auto record_input(auto input, std::source_location where) {
    using Fields = typename struct_traits<T>::template member_views<dsl::Value>;
    return Fields{InputFactory<T, decltype(input)>{input, where}};
}

// Each write records an ordinary stage output in the current control-flow block.
// Keeping the typed output proxy also preserves recording lifetime checks.
template <RegisteredStruct T> struct OutputFactory {
    using Output = VertexOutput<typename Record<T>::Outputs>;
    Output output;
    std::source_location where;

    template <typename F> struct Slot {
        const Output output;
        std::source_location where;
        void (*write)(const Output &, const dsl::Value<F> &, std::source_location);

        void operator=(const dsl::Value<F> &value) const { write(output, value, where); }
    };

    template <auto Member> auto get() const {
        using F = std::remove_cvref_t<decltype(std::declval<T>().*Member)>;
        return Slot<F>{output, where, [](const Output &out, const dsl::Value<F> &value, std::source_location loc) {
            out.template set<member_index<T, Member>()>(value, loc);
        }};
    }

    auto clip_position() const {
        return Slot<float4>{output, where, [](const Output &out, const dsl::Float4 &value, std::source_location loc) {
            out.position(value, loc);
        }};
    }
};

template <RegisteredStruct T> struct VertexFields
    : struct_traits<T>::template member_views<OutputFactory<T>::template Slot> {
    using Fields = typename struct_traits<T>::template member_views<OutputFactory<T>::template Slot>;
    typename OutputFactory<T>::template Slot<float4> position;

    explicit VertexFields(OutputFactory<T> factory) : Fields{factory}, position{factory.clip_position()} {}
};

template <typename Vertex, typename Varyings, typename F> struct VertexDefinition {
    F function;
    std::source_location where;

    void operator()(auto input, auto output, auto... resources) {
        std::invoke(function, record_input<Vertex>(input, where),
                    VertexFields<Varyings>{{output, where}}, resources...);
    }
};

template <typename Varyings, typename F> struct FragmentDefinition {
    F function;
    std::source_location where;

    void operator()(auto input, auto output, auto... resources) {
        const dsl::Float4 color = std::invoke(function, record_input<Varyings>(input, where), resources...);
        output.color(color, where);
    }
};

} // namespace detail

template <RegisteredStruct Vertex> [[nodiscard]] VertexLayout vertex_layout() {
    return detail::Record<Vertex>::layout();
}

template <RegisteredStruct Vertex, RegisteredStruct Varyings, typename Resources = EmptyResources, typename F>
[[nodiscard]] auto vertex_shader(F definition, std::source_location where = std::source_location::current()) {
    static_assert(!detail::Record<Varyings>::has_position, "Raster varyings reserve position for clip-space output");
    return make_vertex_shader<typename detail::Record<Vertex>::Attributes, typename detail::Record<Varyings>::Outputs,
                              Resources>(detail::VertexDefinition<Vertex, Varyings, F>{std::move(definition), where});
}

template <RegisteredStruct Varyings, typename Resources = EmptyResources, typename F>
[[nodiscard]] auto fragment_shader(F definition, std::source_location where = std::source_location::current()) {
    static_assert(!detail::Record<Varyings>::has_position, "Raster varyings reserve position for clip-space output");
    return make_fragment_shader<typename detail::Record<Varyings>::Inputs, StageIO<Color<>>, Resources>(
        detail::FragmentDefinition<Varyings, F>{std::move(definition), where});
}

} // namespace runes::graphics
