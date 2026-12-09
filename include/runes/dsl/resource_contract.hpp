#pragma once
#include <array>
#include <tuple>
#include <type_traits>
#include <utility>
#include <runes/core/fixed_string.hpp>
#include <runes/dsl/resource_parameter.hpp>

namespace runes {
template<FixedString Name, typename Proxy>
struct Resource {
    using proxy_type = Proxy;
    static constexpr auto name = Name;
};

namespace detail {

template<typename... Named>
[[nodiscard]] consteval bool unique_names() {
    if constexpr (sizeof...(Named) == 0u) {
        return true;
    } else {
        constexpr std::array names{Named::name.view()...};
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
    static_assert(detail::unique_names<Slots...>(),
                  "resource names must be unique");
    using slots = std::tuple<Slots...>;
    using proxy_types = std::tuple<typename Slots::proxy_type...>;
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

    template <std::size_t... I>
    explicit ShaderResources(dsl::detail::Recorder &builder, std::index_sequence<I...>)
        : _resources{
              dsl::detail::make_placeholder<typename Slots::proxy_type>(builder, static_cast<std::uint32_t>(I))...} {}

  public:
    explicit ShaderResources(std::tuple<typename Slots::proxy_type...> resources) : _resources{std::move(resources)} {}
    explicit ShaderResources(dsl::detail::Recorder &builder)
        : ShaderResources{builder, std::index_sequence_for<Slots...>{}} {}

    template<FixedString Name>
    [[nodiscard]] auto get() const {
        constexpr auto index = find_resource_slot<Name, Slots...>::index;
        static_assert(index != static_cast<std::size_t>(-1),
                      "resource name is not present in the resource contract");
        return std::get<index>(_resources);
    }
};

} // namespace detail

template<typename Contract> using Resources = detail::ShaderResources<Contract>;
} // namespace runes
