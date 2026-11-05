#pragma once
#include <runes/ir/passes/pipeline.hpp>

namespace runes::ir {
struct ExpansionContribution {
    std::string function;
    std::uint64_t recorded_hash{};
    // First invocation location; counters aggregate this recorded definition.
    SourceLocation call_site;
    std::size_t invocations{}, nodes{}, statements{}, private_allocations{};
};
struct TranslationDiagnostics {
    StageMetrics recorded, expanded;
    double record_validation_ms{}, expansion_ms{}, expanded_validation_ms{};
    std::vector<ExpansionContribution> expansion_sources;
};
[[nodiscard]] std::string dump_diagnostics(const TranslationDiagnostics &);
} // namespace runes::ir
