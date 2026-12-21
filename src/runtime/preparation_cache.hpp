#pragma once

#include "core/compile_cache.hpp"
#include <runes/runtime/kernel.hpp>
#include <runes/runtime/rhi/device_interface.hpp>

namespace runes::rhi {

// The validated AST fixes parameter descriptors. The collected indices fix
// aliases, and each immutable buffer publishes its specialization data once.
// A caller may edit a FunctionBindings table between Kernel::create calls.
struct PreparationLookup {
    const std::shared_ptr<const ast::Function> &ast;
    std::span<const std::uint32_t> indices;
    std::span<const CaptureBinding> captures;
    CompileOptions options;
};
struct PreparationKey {
    std::weak_ptr<const ast::Function> ast;
    CompileOptions options;
    std::vector<std::uint32_t> indices;
    std::vector<std::weak_ptr<ResourceState>> resources;

    explicit PreparationKey(const PreparationLookup &lookup)
        : ast{lookup.ast}, options{lookup.options},
          indices{lookup.indices.begin(), lookup.indices.end()} {
        resources.reserve(lookup.captures.size());
        for (const auto &capture : lookup.captures) resources.emplace_back(capture.resource);
    }

    bool operator==(const PreparationLookup &lookup) const {
        if (options != lookup.options || ast.lock() != lookup.ast ||
            !std::ranges::equal(indices, lookup.indices) || resources.size() != lookup.captures.size())
            return false;
        for (std::size_t i = 0; i < resources.size(); ++i)
            if (resources[i].lock() != lookup.captures[i].resource) return false;
        return true;
    }
};
struct Preparation {
    std::shared_ptr<const compiler::PreparedEntry> prepared;
    std::shared_ptr<const std::vector<ImmutableSpecializationBinding>> immutable_bindings;
};
struct DeviceImpl::PreparationCache : runes::detail::CompileCache<PreparationKey, Preparation> {};

} // namespace runes::rhi
