#include <runes/runtime/diagnostics.hpp>
#include <sstream>

namespace runes {
void PreparationDiagnostics::merge(ir::TranslationDiagnostics source) {
    recorded = source.recorded;
    expanded = source.expanded;
    record_validation_ms = source.record_validation_ms;
    expansion_ms = source.expansion_ms;
    finalization_validation_ms = source.expanded_validation_ms;
    expansion_sources = std::move(source.expansion_sources);
}
void PreparationDiagnostics::merge(ir::OptimizationDiagnostics source) {
    optimization_enabled = source.optimization_enabled;
    expanded = source.expanded;
    optimized = source.optimized;
    expanded_validation_ms = source.expanded_validation_ms;
    optimization_ms = source.optimization_ms;
    optimized_validation_ms = source.optimized_validation_ms;
    optimizations = std::move(source.optimizations);
    optimization_passes = std::move(source.optimization_passes);
    iterations = source.iterations;
    exit_reason = source.exit_reason;
}
std::string dump_diagnostics(const PreparationDiagnostics &d) {
    std::ostringstream out;
    out << "IR preparation optimize=" << d.optimization_enabled << '\n';
    auto stage = [&](const char *name, const ir::StageMetrics &m) {
        out << name << ": functions=" << m.functions << " nodes=" << m.nodes << " locals=" << m.locals
            << " blocks=" << m.blocks << " statements=" << m.statements << " parameters=" << m.parameters
            << " private=" << m.private_allocations << '/' << m.private_bytes << "B shared=" << m.shared_allocations
            << '/' << m.shared_bytes << "B\n";
    };
    stage("recorded", d.recorded);
    stage("expanded", d.expanded);
    stage("optimized", d.optimized);
    out << "pipeline: iterations=" << d.iterations << " exit=" << ir::to_string(d.exit_reason) << '\n';
    out << "milliseconds: record=" << d.recording_ms << " record_validate=" << d.record_validation_ms
        << " expand=" << d.expansion_ms << " finalization_validate=" << d.finalization_validation_ms
        << " expanded_validate=" << d.expanded_validation_ms << " optimize=" << d.optimization_ms
        << " optimized_validate=" << d.optimized_validation_ms << '\n';
    out << "optimizations: copy_candidates=" << d.optimizations.copy_candidates
        << " copies=" << d.optimizations.copies_propagated << " constants=" << d.optimizations.constants_folded
        << " branches=" << d.optimizations.branches_removed
        << " dead_statements=" << d.optimizations.dead_statements_removed
        << " dead_nodes=" << d.optimizations.dead_nodes_removed
        << " dead_blocks=" << d.optimizations.dead_blocks_removed << " reused=" << d.optimizations.expressions_reused
        << " table_components=" << d.optimizations.table_components_folded
        << " value_classes=" << d.optimizations.value_classes_specialized
        << " fact_bytes=" << d.optimizations.fact_bytes << " budget_fallbacks=" << d.optimizations.budget_fallbacks
        << " dataflow_iterations=" << d.optimizations.dataflow_iterations
        << " private_reads=" << d.optimizations.private_reads_forwarded
        << " private_writes_removed=" << d.optimizations.private_writes_removed
        << " region_expressions_reused=" << d.optimizations.regional_expressions_reused
        << " immutable_reads=" << d.optimizations.immutable_reads_reused << '\n';
    for (const auto &pass : d.optimization_passes)
        out << "pass: " << pass.name << " iteration=" << pass.iteration << " milliseconds=" << pass.elapsed_ms
            << " nodes=" << pass.before.nodes << "->" << pass.after.nodes << " statements=" << pass.before.statements
            << "->" << pass.after.statements << " constants=" << pass.constants_folded
            << " branches=" << pass.branches_removed << " dead_nodes=" << pass.dead_nodes_removed
            << " dead_statements=" << pass.dead_statements_removed << " reused=" << pass.expressions_reused
            << " private_forwarded=" << pass.private_reads_forwarded
            << " changed=" << pass.changed << " exit=" << ir::to_string(pass.exit_reason)
            << " immutable_reused=" << pass.immutable_reads_reused << '\n';
    for (const auto &fallback : d.optimizations.fallbacks)
        out << "fallback: " << fallback.reason << " count=" << fallback.count << '\n';
    for (const auto &s : d.expansion_sources) {
        out << "source " << s.function << " hash=" << s.recorded_hash << " calls=" << s.invocations
            << " nodes=" << s.nodes << " statements=" << s.statements << " private=" << s.private_allocations << " at "
            << s.call_site.file << ':' << s.call_site.line << '\n';
        for (const auto &call : s.decisions)
            out << "  " << (call.retained ? "preserve" : "inline") << " ops=" << call.operations << " ("
                << call.reason << ") at " << call.location.file << ':' << call.location.line << '\n';
    }
    return out.str();
}
} // namespace runes
