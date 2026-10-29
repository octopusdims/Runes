#pragma once

#include <runes/ir.hpp>
#include <algorithm>
#include <vector>

namespace runes::codegen::detail {

struct TextureUsage {
    bool sampled{};
    bool directly_read{};

    [[nodiscard]] bool conflicts(ir::Access access) const {
        return sampled && (directly_read || access != ir::Access::read);
    }

    [[nodiscard]] const char *msl_access_name(ir::Access access) const {
        switch (access) {
        case ir::Access::read:
            return sampled ? "sample" : "read";
        case ir::Access::write:
            return "write";
        case ir::Access::read_write:
            return "read_write";
        }
        return "";
    }
};

// Analyze validated IR once, then share the result between resource validation
// and declarations. Unused nodes still contribute, as in the original scans.
inline std::vector<TextureUsage> texture_usage(const ir::Function &function) {
    if (std::none_of(function.parameters.begin(), function.parameters.end(),
                     [](const auto &p) { return p.kind == ir::ParameterKind::texture; }))
        return {};
    std::vector<TextureUsage> result(function.parameters.size());
    for (const auto &node : function.nodes) {
        if (node.kind == ir::NodeKind::texture_sample_level) result[node.index].sampled = true;
        if (node.kind == ir::NodeKind::texture_read) result[node.index].directly_read = true;
    }
    return result;
}

} // namespace runes::codegen::detail
