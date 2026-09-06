#pragma once

#include <expected>
#include <functional>
#include <optional>

#include <runes/error.hpp>

namespace runes {

struct SubmissionProfile {
    // Host time from backend enqueue to completion (including queue/dependency waits).
    double elapsed_ms{0};
    // Whole GPU command buffer, not a kernel-only measurement. Absent on host backends.
    std::optional<double> gpu_ms;
};

using CompletionCallback = std::function<void(std::expected<SubmissionProfile, Error>)>;

} // namespace runes
