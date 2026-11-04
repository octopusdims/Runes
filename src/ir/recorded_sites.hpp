#pragma once
#include <runes/ir/recorded_function.hpp>
#include <utility>

namespace runes::ir::recording {
struct Failure {
    Error error;
};
[[noreturn]] inline void fail(std::string message, SourceLocation location = {},
                              ErrorCode code = ErrorCode::invalid_program) {
    throw Failure{Error{.code = code, .message = std::move(message), .location = std::move(location)}};
}
class RecordedSites {
    struct Site {
        const CallSite *call{};
        const ReturnSite *returned{};
        bool claimed{};
    };
    std::vector<std::size_t> block_offsets;
    std::vector<Site> sites;

  public:
    explicit RecordedSites(const RecordedFunction &function) {
        if (function.calls.empty() && function.returns.empty()) return;
        const auto &blocks = function.body->blocks;
        block_offsets.reserve(blocks.size());
        std::size_t count = 0;
        for (const auto &block : blocks) {
            block_offsets.push_back(count);
            count += block.statements.size();
        }
        sites.resize(count);
        const auto add = [&](const auto &values, auto member) {
            for (const auto &value : values) {
                // Leave malformed anchors to the validator, preserving its
                // diagnostic order and the first site at each valid anchor.
                if (value.block >= blocks.size() || value.statement >= blocks[value.block].statements.size()) continue;
                auto &slot = sites[block_offsets[value.block] + value.statement].*member;
                if (!slot) slot = &value;
            }
        };
        add(function.calls, &Site::call);
        add(function.returns, &Site::returned);
    }
    Site at(BlockId block, std::size_t statement) const {
        return sites.empty() ? Site{} : sites[block_offsets[block] + statement];
    }
    bool claim(BlockId block, std::size_t statement) {
        return !std::exchange(sites[block_offsets[block] + statement].claimed, true);
    }
};
} // namespace runes::ir::recording
