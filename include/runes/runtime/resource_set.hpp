#pragma once
#include <span>
#include <runes/dsl/resource_contract.hpp>
#include <runes/runtime/binding.hpp>

namespace runes {
template<FixedString Name, typename RuntimeResource>
struct NamedResource {
    static constexpr auto name = Name;
    using resource_type = RuntimeResource;
    std::conditional_t<RegisteredBindingGroup<RuntimeResource>, std::vector<rhi::ResourceBinding>,
                       rhi::ResourceBinding> resource;
};

template<FixedString Name, typename RuntimeResource>
[[nodiscard]] NamedResource<Name, RuntimeResource> bind(const RuntimeResource &resource) {
    if constexpr (RegisteredBindingGroup<RuntimeResource>)
        return {detail::bind_arguments(resource)};
    else
        return {detail::bind_argument(resource)};
}

template<typename Contract>
class ResourceSet {
private:
  std::vector<runes::rhi::ResourceBinding> _bindings;
  template <typename C, typename... Bindings> friend auto bind_resources(Bindings &&...bindings);

  explicit ResourceSet(std::vector<runes::rhi::ResourceBinding> bindings) : _bindings{std::move(bindings)} {}

public:
    ResourceSet() requires(Contract::size == 0u) = default;
    [[nodiscard]] std::span<const rhi::ResourceBinding> bindings() const & noexcept { return _bindings; }
    std::span<const rhi::ResourceBinding> bindings() const && = delete;
    [[nodiscard]] std::vector<rhi::ResourceBinding> take_bindings() && { return std::move(_bindings); }
};

template<typename Contract, typename... Bindings>
[[nodiscard]] auto bind_resources(Bindings &&...bindings) {
    static_assert(sizeof...(Bindings) == Contract::size,
                  "every resource must be bound exactly once");
    static_assert(detail::unique_names<std::remove_cvref_t<Bindings>...>(),
                  "resource binding names must be unique");
    auto tuple = std::forward_as_tuple(std::forward<Bindings>(bindings)...);
    std::vector<runes::rhi::ResourceBinding> ordered;
    ordered.reserve(Contract::size);
    [&]<typename... Slots>(std::type_identity<ResourceContract<Slots...>>) {
        ([&] {
            constexpr auto index = detail::find_resource_slot<
                Slots::name, std::remove_cvref_t<Bindings>...>::index;
            static_assert(index != static_cast<std::size_t>(-1),
                          "a named resource is missing");
            auto &&named = std::get<index>(tuple);
            using runtime_type = typename std::remove_cvref_t<decltype(named)>::resource_type;
            static_assert(runes::detail::binding_compatible_v<
                              typename Slots::proxy_type, runtime_type>,
                          "resource type or access mode does not match its contract");
            if constexpr (RegisteredBindingGroup<runtime_type>)
                ordered.insert(ordered.end(), named.resource.begin(), named.resource.end());
            else
                ordered.emplace_back(named.resource);
        }(), ...);
    }(std::type_identity<Contract>{});
    return ResourceSet<Contract>{std::move(ordered)};
}

} // namespace runes
