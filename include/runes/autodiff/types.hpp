#pragma once

#include <cstddef>
#include <cstdint>

namespace runes::ad {
inline constexpr std::uint32_t algorithm_version = 1;
enum class Mode : std::uint8_t { jvp, vjp, grad };

struct TransformOptions {
    std::size_t max_source_nodes{65'536};
    std::size_t max_generated_nodes{262'144};
    std::size_t max_generated_statements{262'144};
    std::size_t max_call_depth{64};
    std::size_t max_loop_iterations{64};
    std::size_t max_total_unrolled_iterations{4'096};
    std::size_t max_normalized_values{262'144};
    std::size_t max_saved_bytes{1'048'576};
};
struct TransformReport {
    std::uint32_t algorithm_version{ad::algorithm_version};
    Mode mode{Mode::jvp};
    std::size_t source_functions{}, source_nodes{}, expanded_calls{}, unrolled_iterations{};
    std::size_t normalized_values{}, active_float_lanes{};
    std::size_t generated_nodes{}, generated_statements{};
    std::size_t saved_primal_lanes{}, saved_predicates{}, saved_bytes{};
    double transform_ms{};
};
} // namespace runes::ad
