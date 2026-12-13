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
    // Compute overflow or alias specialization uses [[id(slot)]] fields in an
    // argument buffer at buffer(0).
    // Otherwise slots name the stage's direct buffer/texture/sampler tables.
    bool uses_argument_buffer{false};
    std::uint32_t value_words{};
};

// Target lowering: the semantic IR has no physical binding slots.
[[nodiscard]] std::expected<BindingLayout, Error> msl_binding_layout(const ir::Function &function);
[[nodiscard]] std::expected<BindingLayout, Error> msl_binding_layout(const ir::Function &function,
                                                                  bool force_argument_buffer);

} // namespace runes::codegen
