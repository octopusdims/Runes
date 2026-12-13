#pragma once

#include <expected>
#include <functional>
#include <optional>
#include <string>
#include <vector>
#include <cstddef>

#include <runes/error.hpp>

namespace runes {

struct GpuInterval {
    std::string name;
    double gpu_ms{};
};

struct SubmissionProfile {
    // Host time from backend enqueue to completion (including queue/dependency waits).
    double elapsed_ms{0};
    // Whole GPU command buffer, not a kernel-only measurement. Absent on host backends.
    std::optional<double> gpu_ms;
    std::size_t dispatch_count{}, dependency_count{};
    // In recording order, including repeated labels. Empty if timings are unavailable.
    std::vector<GpuInterval> intervals;
};

using CompletionCallback = std::function<void(std::expected<SubmissionProfile, Error>)>;

} // namespace runes
