#pragma once
#include <functional>
#include <runes/dsl/kernel.hpp>
#include <runes/dsl/resource_contract.hpp>

namespace runes::dsl {
namespace detail {
template<typename Contract, typename Definition> struct ResourceDefinition;
template<typename... Slots, typename Definition>
struct ResourceDefinition<ResourceContract<Slots...>, Definition> {
    Definition definition;
    void operator()(typename Slots::proxy_type... resources) {
        std::invoke(definition, Resources<ResourceContract<Slots...>>{
            std::tuple<typename Slots::proxy_type...>{std::move(resources)...}});
    }
};
}
template<unsigned Dimensions, typename Contract, typename Definition>
class ResourceKernel : public KernelDefinition<Dimensions, detail::ResourceDefinition<Contract, Definition>> {
    using Base = KernelDefinition<Dimensions, detail::ResourceDefinition<Contract, Definition>>;
  public:
    using resource_contract = Contract;
    [[nodiscard]] ResourceKernel with_block_size(ThreadgroupSize size) const {
        return this->variant(*this, size);
    }
    explicit ResourceKernel(Definition definition) : Base{{std::move(definition)}} {
        static_assert(Dimensions >= 1 && Dimensions <= 3, "kernel dimensions must be 1, 2 or 3");
    }
};
template<unsigned Dimensions, typename Contract, typename Definition>
[[nodiscard]] auto make_kernel(Definition definition) {
    return ResourceKernel<Dimensions, Contract, std::decay_t<Definition>>{std::move(definition)};
}
} // namespace runes::dsl
namespace runes { using dsl::make_kernel; }
