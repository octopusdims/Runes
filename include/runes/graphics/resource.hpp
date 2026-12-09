#pragma once
// Compatibility imports; contracts belong to DSL, bindings to Runtime.
#include <runes/dsl/resource_contract.hpp>
#include <runes/runtime/resource_set.hpp>

namespace runes::graphics {
using runes::Resource;
using runes::ResourceContract;
using runes::EmptyResources;
using runes::Resources;
using runes::ResourceSet;
using runes::NamedResource;
using runes::bind;
using runes::bind_resources;
namespace detail { using runes::detail::ShaderResources; }
} // namespace runes::graphics
