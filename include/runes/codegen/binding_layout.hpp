#pragma once

#include <cstdint>
#include <expected>
#include <vector>
#include <runes/ir.hpp>

namespace runes::codegen {

struct ParameterBinding {
    ir::ParameterKind kind{};
    std::uint32_t slot{0};
};

struct BindingLayout {
    std::vector<ParameterBinding> parameters;
    std::uint32_t metadata_buffer_slot{0};
};

// Target lowering: the semantic IR has no physical binding slots.
[[nodiscard]] std::expected<BindingLayout, Error> msl_binding_layout(const ir::Function &function);

} // namespace runes::codegen
