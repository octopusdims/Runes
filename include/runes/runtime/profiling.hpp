#pragma once

#include <cstdint>
#include <expected>
#include <functional>
#include <optional>
#include <string>
#include <variant>
#include <vector>
#include <runes/core/dispatch_size.hpp>
#include <cstddef>

#include <runes/error.hpp>

namespace runes {

// Read once per process. Extra queries, labels and per-dispatch metadata are opt-in.
[[nodiscard]] bool kernel_profiling_enabled() noexcept;

// These values describe a compiled executable. They are never dispatch counters.
struct ExecutableStatistic {
    std::string kernel_id, executable, name, description;
    std::variant<bool, std::int64_t, std::uint64_t, double> value;
};

struct KernelProfile {
    std::string kernel_id, label;
    std::size_t command_index{};
    DispatchSize grid, block;
    std::size_t read_bindings{}, write_bindings{}, shared_bytes{}, private_bytes{};
    std::optional<double> gpu_ms, cpu_ms;
    std::string timing_source{"unavailable"};
};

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
    std::vector<KernelProfile> kernels;
    std::optional<double> queue_ms, dependency_wait_ms;
};

using CompletionCallback = std::function<void(std::expected<SubmissionProfile, Error>)>;

} // namespace runes
