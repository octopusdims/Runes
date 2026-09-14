#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include <runes/dsl/detail/resource_parameter.hpp>
#include <runes/graphics/stage_io.hpp>
#include <runes/runtime/detail/binding.hpp>

namespace runes::graphics {

template<FixedString Name, typename Proxy>
struct Resource {
    using proxy_type = Proxy;
    static constexpr auto name = Name;
};

namespace detail {

template<typename... Slots>
[[nodiscard]] consteval bool unique_resource_names() {
    if constexpr (sizeof...(Slots) == 0u) {
        return true;
    } else {
        constexpr std::array names{Slots::name.view()...};
        for (std::size_t i = 0; i < names.size(); ++i) {
            for (std::size_t j = i + 1u; j < names.size(); ++j) {
                if (names[i] == names[j]) { return false; }
            }
        }
        return true;
    }
}

template<FixedString Name, typename... Slots>
struct find_resource_slot;

template<FixedString Name>
struct find_resource_slot<Name> {
    using type = void;
    static constexpr std::size_t index = static_cast<std::size_t>(-1);
};

template<FixedString Name, typename First, typename... Rest>
struct find_resource_slot<Name, First, Rest...> {
private:
    using tail = find_resource_slot<Name, Rest...>;
    static constexpr bool matches = First::name.view() == Name.view();

public:
    using type = std::conditional_t<matches, First, typename tail::type>;
    static constexpr std::size_t index = matches ? 0u :
        (tail::index == static_cast<std::size_t>(-1) ? tail::index : tail::index + 1u);
};

template<typename Contract>
struct resource_contract_traits;

} // namespace detail

template<typename... Slots>
struct ResourceContract {
    static_assert(detail::unique_resource_names<Slots...>(),
                  "graphics resource names must be unique");
    using slots = std::tuple<Slots...>;
    static constexpr std::size_t size = sizeof...(Slots);
};

using EmptyResources = ResourceContract<>;

namespace detail {

template<typename... Slots>
struct resource_contract_traits<ResourceContract<Slots...>> {
    template<FixedString Name>
    using slot = typename find_resource_slot<Name, Slots...>::type;
    template<FixedString Name>
    static constexpr std::size_t index = find_resource_slot<Name, Slots...>::index;
};

template<typename Contract>
class ShaderResources;

template<typename... Slots>
class ShaderResources<ResourceContract<Slots...>> {
private:
    std::tuple<typename Slots::proxy_type...> _resources;

    template<std::size_t... I>
    explicit ShaderResources(dsl::detail::FunctionBuilder &builder,
                             std::index_sequence<I...>)
        : _resources{dsl::detail::make_placeholder<typename Slots::proxy_type>(
              builder, static_cast<std::uint32_t>(I))...} {}

public:
    explicit ShaderResources(dsl::detail::FunctionBuilder &builder)
        : ShaderResources{builder, std::index_sequence_for<Slots...>{}} {}

    template<FixedString Name>
    [[nodiscard]] auto get() const {
        constexpr auto index = find_resource_slot<Name, Slots...>::index;
        static_assert(index != static_cast<std::size_t>(-1),
                      "resource name is not present in the shader contract");
        return std::get<index>(_resources);
    }
};

} // namespace detail

template<FixedString Name, typename RuntimeResource>
struct NamedResource {
    static constexpr auto name = Name;
    RuntimeResource *resource;
};

template<FixedString Name, typename RuntimeResource>
[[nodiscard]] NamedResource<Name, RuntimeResource> bind(RuntimeResource &resource) {
    return {&resource};
}

namespace detail {

template<FixedString Name, typename... Bindings>
struct find_named_binding;

template<FixedString Name>
struct find_named_binding<Name> {
    static constexpr std::size_t index = static_cast<std::size_t>(-1);
};

template<FixedString Name, typename First, typename... Rest>
struct find_named_binding<Name, First, Rest...> {
private:
    using tail = find_named_binding<Name, Rest...>;
    static constexpr bool matches = First::name.view() == Name.view();

public:
    static constexpr std::size_t index = matches ? 0u :
        (tail::index == static_cast<std::size_t>(-1) ? tail::index : tail::index + 1u);
};

template<typename... Bindings>
[[nodiscard]] consteval bool unique_binding_names() {
    if constexpr (sizeof...(Bindings) == 0u) {
        return true;
    } else {
        constexpr std::array names{Bindings::name.view()...};
        for (std::size_t i = 0; i < names.size(); ++i) {
            for (std::size_t j = i + 1u; j < names.size(); ++j) {
                if (names[i] == names[j]) { return false; }
            }
        }
        return true;
    }
}

} // namespace detail

template<typename Contract>
class ResourceSet {
private:
    std::vector<runes::detail::ResourceBinding> _bindings;
    template<typename, typename, typename>
    friend class RenderPipeline;
    template<typename C, typename... Bindings>
    friend auto bind_resources(Bindings &&...bindings);

    explicit ResourceSet(std::vector<runes::detail::ResourceBinding> bindings)
        : _bindings{std::move(bindings)} {}

public:
    ResourceSet() requires(Contract::size == 0u) = default;
};

template<typename Contract, typename... Bindings>
[[nodiscard]] auto bind_resources(Bindings &&...bindings) {
    static_assert(sizeof...(Bindings) == Contract::size,
                  "every graphics resource must be bound exactly once");
    static_assert(detail::unique_binding_names<std::remove_cvref_t<Bindings>...>(),
                  "graphics resource binding names must be unique");
    auto tuple = std::forward_as_tuple(std::forward<Bindings>(bindings)...);
    std::vector<runes::detail::ResourceBinding> ordered;
    ordered.reserve(Contract::size);
    [&]<typename... Slots>(std::type_identity<ResourceContract<Slots...>>) {
        ([&] {
            constexpr auto index = detail::find_named_binding<
                Slots::name, std::remove_cvref_t<Bindings>...>::index;
            static_assert(index != static_cast<std::size_t>(-1),
                          "a named graphics resource is missing");
            auto &&named = std::get<index>(tuple);
            using runtime_type = std::remove_reference_t<decltype(*named.resource)>;
            static_assert(runes::detail::binding_compatible_v<
                              typename Slots::proxy_type, runtime_type>,
                          "graphics resource type or access mode does not match its contract");
            ordered.emplace_back(named.resource->binding());
        }(), ...);
    }(std::type_identity<Contract>{});
    return ResourceSet<Contract>{std::move(ordered)};
}

} // namespace runes::graphics
