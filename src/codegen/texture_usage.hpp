#pragma once

#include <runes/ir.hpp>
#include <algorithm>
#include <vector>

namespace runes::codegen::detail {

struct TextureUsage {
    bool sampled{};
    bool directly_read{};

    [[nodiscard]] bool conflicts(runes::ResourceAccess access) const {
        return sampled && (directly_read || access != runes::ResourceAccess::read);
    }
};

// Analyze validated IR once, then share the result between resource validation
// and declarations. Unused nodes still contribute, as in the original scans.
inline std::vector<TextureUsage> texture_usage(const ir::Function &function) {
    if (std::none_of(function.parameters.begin(), function.parameters.end(),
                     [](const auto &p) { return p.kind == runes::ParameterKind::texture; }))
        return {};
    std::vector<TextureUsage> result(function.parameters.size());
    for (std::size_t i = 0; i < function.parameters.size(); ++i)
        result[i].sampled = function.parameters[i].texture_count != 0;
    for (const auto &node : function.nodes) {
        if (node.kind == ir::NodeKind::texture_sample_level) result[node.index].sampled = true;
        if (node.kind == ir::NodeKind::texture_read) result[node.index].directly_read = true;
    }
    return result;
}

} // namespace runes::codegen::detail
