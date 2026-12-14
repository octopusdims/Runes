#pragma once

#include <cstdint>
#include <expected>
#include <vector>
#include <runes/ir.hpp>

namespace runes::codegen {

struct ParameterBinding {
    runes::ParameterKind kind{};
    // Values use a word offset after the metadata size table, independent of the resource ABI.
    std::uint32_t slot{0};
};

struct BindingLayout {
    std::vector<ParameterBinding> parameters;
    std::uint32_t metadata_buffer_slot{0};
    // Compute indirect bindings use [[id(slot)]] for all resources. Raster
    // stages put only texture tables in their argument buffer, keeping the
    // direct buffer, texture and sampler slots of the remaining parameters.
    bool uses_argument_buffer{false};
    std::uint32_t value_words{};
    std::uint32_t argument_buffer_slot{};
};

// Target lowering: the semantic IR has no physical binding slots.
[[nodiscard]] std::expected<BindingLayout, Error> msl_binding_layout(const ir::Function &function);
[[nodiscard]] std::expected<BindingLayout, Error> msl_binding_layout(const ir::Function &function,
                                                                  bool force_argument_buffer);

} // namespace runes::codegen
