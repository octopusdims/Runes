#pragma once

#include <runes/ir/passes/pipeline.hpp>
#include <algorithm>

namespace runes::ir::detail {

struct SpecializationWorkBudget {
    static constexpr std::size_t default_limit = 1048576;
    std::size_t remaining{default_limit};
    bool exhausted{};

    [[nodiscard]] bool charge(std::size_t amount = 1) noexcept {
        if (amount > remaining) {
            remaining = 0;
            exhausted = true;
            return false;
        }
        remaining -= amount;
        return true;
    }
};

[[nodiscard]] inline std::size_t remaining_growth(std::size_t limit, std::size_t used) noexcept {
    return limit - std::min(limit, used);
}

inline void record_fallback(OptimizationStatistics &statistics, const char *reason, bool budget) {
    if (budget) ++statistics.budget_fallbacks;
    const auto found = std::find_if(statistics.fallbacks.begin(), statistics.fallbacks.end(),
                                    [&](const auto &entry) { return entry.reason == reason; });
    if (found != statistics.fallbacks.end())
        ++found->count;
    else
        statistics.fallbacks.push_back({reason, 1});
}

} // namespace runes::ir::detail
