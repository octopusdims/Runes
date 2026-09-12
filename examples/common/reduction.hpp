#pragma once

#include "compute_workloads.hpp"
#include <limits>
#include <span>

namespace runes::examples::workloads {

// The device emits one partial sum per 64-lane group. The host combines
// those partials after one dispatch and one explicit readback.
[[nodiscard]] inline std::expected<std::uint64_t, Error> reduce_sum(const Device &device,
                                                           std::span<const std::uint32_t> values) {
    if (values.empty()) { return std::uint64_t{0}; }
    if (values.size() > std::numeric_limits<std::uint32_t>::max() - reduction_group_size + 1u) {
        return std::unexpected(Error{.code = ErrorCode::invalid_binding,
                                     .message = "reduction exceeds the 32-bit dispatch range"});
    }
    // The DSL has u32 arithmetic; reject overflowing group sums rather than
    // silently returning a wrapped result. Host aggregation itself uses u64.
    std::uint64_t group_sum = 0;
    for (std::size_t i = 0; i < values.size(); ++i) {
        if (i % reduction_group_size == 0u) { group_sum = 0u; }
        group_sum += values[i];
        if (group_sum > std::numeric_limits<std::uint32_t>::max()) {
            return std::unexpected(Error{.code = ErrorCode::invalid_binding,
                                         .message = "a 64-value reduction group exceeds u32 capacity"});
        }
    }
    auto uploaded = device.create_buffer<std::uint32_t>(values);
    if (!uploaded) { return std::unexpected(uploaded.error()); }
    const auto groups = static_cast<std::uint32_t>((values.size() + reduction_group_size - 1u) /
                                                    reduction_group_size);
    auto partials = device.create_buffer<std::uint32_t>(groups);
    auto pipeline = device.compile(make_reduction_kernel(*uploaded));
    if (!pipeline) { return std::unexpected(pipeline.error()); }
    CommandEncoder commands;
    if (auto recorded = commands.dispatch((*pipeline)(partials), groups * reduction_group_size,
                                           reduction_group_size); !recorded) {
        return std::unexpected(recorded.error());
    }
    auto submission = device.submit(std::move(commands));
    if (!submission) { return std::unexpected(submission.error()); }
    if (auto finished = submission->wait(); !finished) { return std::unexpected(finished.error()); }
    auto sums = partials.download();
    if (!sums) { return std::unexpected(sums.error()); }
    std::uint64_t sum = 0;
    for (std::uint32_t partial : *sums) { sum += partial; }
    return sum;
}

} // namespace runes::examples::workloads
