#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <map>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace runes::bench {

inline std::string json_string(const std::string &value) {
    std::ostringstream out;
    out << '"';
    for (const unsigned char c : value) {
        switch (c) {
        case '"':
            out << "\\\"";
            break;
        case '\\':
            out << "\\\\";
            break;
        case '\n':
            out << "\\n";
            break;
        case '\r':
            out << "\\r";
            break;
        case '\t':
            out << "\\t";
            break;
        default:
            if (c < 32) {
                out << "\\u" << std::hex << std::setw(4) << std::setfill('0') << unsigned(c) << std::dec;
            } else {
                out << c;
            }
        }
    }
    return out.str() + '"';
}

struct Samples {
    std::vector<double> us;
    double minimum() const { return us.empty() ? 0 : *std::min_element(us.begin(), us.end()); }
    double maximum() const { return us.empty() ? 0 : *std::max_element(us.begin(), us.end()); }
    double median() const {
        auto sorted = us;
        std::sort(sorted.begin(), sorted.end());
        const auto n = sorted.size();
        return n ? (sorted[(n - 1) / 2] + sorted[n / 2]) * .5 : 0;
    }
    double percentile(double fraction) const {
        auto sorted = us;
        std::sort(sorted.begin(), sorted.end());
        return sorted.empty() ? 0
                              : sorted[std::min(sorted.size() - 1,
                                                static_cast<std::size_t>(std::ceil(fraction * sorted.size())) - 1)];
    }
};

struct Counts {
    std::uint64_t functions{}, retained_functions{}, nodes{}, statements{}, blocks{}, locals{}, declarations{}, assignments{};
    std::uint64_t local_copy_initializers{}, local_copy_assignments{}, calls{}, returns{}, captures{};
    std::uint64_t parameters{}, private_allocations{}, shared_allocations{};
};

struct Verification {
    std::optional<bool> passed;
    std::string method;
    std::vector<double> actual, expected;
};

struct Result {
    std::string name, variant, pair, device, backend, cache_status;
    unsigned size{}, depth{};
    Counts source, flat, prepared, runtime;
    unsigned items_per_dispatch{}, dispatches_per_batch{};
    std::optional<std::size_t> artifact_bytes;
    std::string call_policy;
    std::uint64_t inline_decisions{}, retained_decisions{};
    std::map<std::string, std::uint64_t> call_reasons;
    Verification verification;
    std::optional<bool> equivalent_pair;
    std::map<std::string, Samples> timings;
    std::uint64_t msl_bytes{}, spirv_bytes{}, spirv_assembly_bytes{};
    bool spirv_available{}, codegen_validation{};
    double callable_setup_us{};
};

inline void write_counts(std::ostream &out, const Counts &c) {
    out << "{\"functions\":" << c.functions << ",\"retained_functions\":" << c.retained_functions
        << ",\"nodes\":" << c.nodes << ",\"statements\":" << c.statements
        << ",\"blocks\":" << c.blocks << ",\"locals\":" << c.locals << ",\"declarations\":" << c.declarations
        << ",\"assignments\":" << c.assignments << ",\"local_copy_initializers\":" << c.local_copy_initializers
        << ",\"local_copy_assignments\":" << c.local_copy_assignments << ",\"calls\":" << c.calls
        << ",\"returns\":" << c.returns << ",\"captures\":" << c.captures << ",\"parameters\":" << c.parameters
        << ",\"private_allocations\":" << c.private_allocations << ",\"shared_allocations\":" << c.shared_allocations
        << '}';
}

inline void write_numbers(std::ostream &out, const std::vector<double> &values) {
    out << '[';
    for (std::size_t i = 0; i < values.size(); ++i) {
        if (i) out << ',';
        out << values[i];
    }
    out << ']';
}

inline void write_boolean(std::ostream &out, std::optional<bool> value) {
    out << (value ? (*value ? "true" : "false") : "null");
}

inline void write_result(std::ostream &out, const Result &r) {
    out << std::setprecision(12) << "{\"type\":\"workload\",\"name\":" << json_string(r.name)
        << ",\"variant\":" << json_string(r.variant) << ",\"pair\":" << json_string(r.pair) << ",\"size\":" << r.size
        << ",\"depth\":" << r.depth << ",\"device\":" << json_string(r.device)
        << ",\"backend\":" << json_string(r.backend) << ",\"cache_status\":" << json_string(r.cache_status)
        << ",\"semantic_verification\":";
    write_boolean(out, r.verification.passed);
    out << ",\"verification_method\":" << json_string(r.verification.method) << ",\"equivalent_pair\":";
    write_boolean(out, r.equivalent_pair);
    out << ",\"actual\":";
    write_numbers(out, r.verification.actual);
    out << ",\"expected\":";
    write_numbers(out, r.verification.expected);
    out << ",\"source_graph\":";
    write_counts(out, r.source);
    out << ",\"flat_ir\":";
    write_counts(out, r.flat);
    out << ",\"prepared_ir\":";
    write_counts(out, r.prepared);
    if (!r.call_policy.empty()) {
        out << ",\"runtime_ir\":";
        write_counts(out, r.runtime);
        out << ",\"items_per_dispatch\":" << r.items_per_dispatch
            << ",\"dispatches_per_batch\":" << r.dispatches_per_batch
            << ",\"artifact_bytes\":" << (r.artifact_bytes ? std::to_string(*r.artifact_bytes) : "null");
        out << ",\"call_policy\":" << json_string(r.call_policy)
            << ",\"inline_decisions\":" << r.inline_decisions
            << ",\"retained_decisions\":" << r.retained_decisions << ",\"call_reasons\":{";
        bool first = true;
        for (const auto &[reason, count] : r.call_reasons) {
            if (!first) out << ',';
            first = false;
            out << json_string(reason) << ':' << count;
        }
        out << '}';
    }
    out << ",\"msl_bytes\":" << r.msl_bytes << ",\"spirv_bytes\":";
    if (r.spirv_available)
        out << r.spirv_bytes;
    else
        out << "null";
    out << ",\"spirv_assembly_bytes\":";
    if (r.spirv_available)
        out << r.spirv_assembly_bytes;
    else
        out << "null";
    out << ",\"codegen_validation\":" << (r.codegen_validation ? "true" : "false")
        << ",\"callable_setup_us\":" << r.callable_setup_us << ",\"timings_us\":{";
    bool first = true;
    for (const auto &[name, sample] : r.timings) {
        if (!first) out << ',';
        first = false;
        out << json_string(name) << ":{\"median\":" << sample.median() << ",\"p95\":" << sample.percentile(.95)
            << ",\"min\":" << sample.minimum() << ",\"max\":" << sample.maximum() << ",\"raw\":";
        write_numbers(out, sample.us);
        out << '}';
    }
    out << "}}\n";
}

inline void write_report(const std::string &path, const std::vector<Result> &results, const std::string &revision,
                         bool smoke, const std::string &metadata) {
    std::ofstream out{path};
    if (!out) {
        throw std::runtime_error{"cannot write report: " + path};
    }
    out << "# DSL cost measurements\n\nRevision: `" << revision << "`. "
        << (smoke ? "Smoke run: validates the harness; timings are not performance evidence.\n\n"
                  : "Measured costs only; this run does not change or optimize the implementation.\n\n")
        << metadata << "\n\n"
        << "Factory construction includes recording and source-graph validation for compute and graphics. Generic inspection expansion is outside construction. Finalization measures source validation, lowering and IR validation. Compiler preparation measures the resource-free API with default optimization and no Runtime immutable facts; it includes finalization. These overlapping columns must not be added. Codegen timings cover the complete MSL/SPIR-V APIs. Device compile timings include validation, lookup, codegen and native work as applicable. They are not pure driver compilation times.\n\n"
        << "Runes-cache misses use an unexecuted fixture on a separate device, releasing every pipeline between samples. Hits keep the first pipeline alive. Driver caches remain uncontrolled. Interpreter compilation has no Runes cache. CPU uses an empty object cache path. Only call_policy measures execution separately.\n\n"
        << "Timing cells below show median / P95 in microseconds. Native Runes-cache misses instead show median [min, max].\n\n"
        << "| Workload / variant | Size / depth | Source / lowered / prepared nodes | Copy-init / copy-store candidates | MSL bytes | SPIR-V bytes | Construct us | Finalize us | Prepare us | MSL us | SPIR-V us |\n"
        << "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n";
    const auto timing = [](const Result &r, const std::string &key) {
        auto i = r.timings.find(key);
        return i == r.timings.end() ? std::string{"N/A"} : [&] {
            std::ostringstream s;
            s << std::fixed << std::setprecision(2) << i->second.median();
            if (key == "runes_cache_miss_compile_api") {
                s << " [" << i->second.minimum() << ", " << i->second.maximum() << ']';
            } else {
                s << " / " << i->second.percentile(.95);
            }
            return s.str();
        }();
    };
    for (const auto &r : results) {
        out << "| " << r.name << " / " << r.variant << " | " << r.size << " / " << r.depth << " | " << r.source.nodes
            << " / " << r.flat.nodes << " / " << r.prepared.nodes << " | " << r.flat.local_copy_initializers << " / "
            << r.flat.local_copy_assignments << " | " << r.msl_bytes << " | "
            << (r.spirv_available ? std::to_string(r.spirv_bytes) : "N/A") << " | " << timing(r, "construction")
            << " | " << timing(r, "finalize_inclusive") << " | " << timing(r, "compiler_prepare_api") << " | " << timing(r, "msl_api") << " | "
            << timing(r, "spirv_api") << " |\n";
    }
    out << "\n| Workload / variant | Size / depth | Device compile us | Runes miss us | Runes hit us | Semantic execution |\n"
        << "|---|---:|---:|---:|---:|---|\n";
    for (const auto &r : results) {
        out << "| " << r.name << " / " << r.variant << " | " << r.size << " / " << r.depth << " | "
            << timing(r, "device_compile_uncached_api") << " | " << timing(r, "runes_cache_miss_compile_api") << " | "
            << timing(r, "runes_cache_hit_compile_api") << " | "
            << (r.verification.passed ? (*r.verification.passed ? "passed" : "FAILED") : "not available") << " |\n";
    }
    bool first_policy = true;
    for (const auto &r : results) {
        if (r.call_policy.empty()) continue;
        if (first_policy) {
            out << "\n## Callable policies\n\n"
                << "Counts describe static call sites. Decisions come from compiler preparation. "
                   "MSL and SPIR-V use the same policy on unoptimized IR. The JSONL records decision reasons.\n\n"
                << "| Workload / policy | Size / depth | Source calls | Inline / retained decisions | "
                   "Prepared calls / helper definitions | MSL bytes | SPIR-V bytes |\n"
                << "|---|---:|---:|---:|---:|---:|---:|\n";
            first_policy = false;
        }
        out << "| " << r.name << " / " << r.call_policy << " | " << r.size << " / " << r.depth << " | "
            << r.source.calls << " | " << r.inline_decisions << " / " << r.retained_decisions << " | "
            << r.prepared.calls << " / " << r.prepared.retained_functions << " | " << r.msl_bytes << " | "
            << (r.spirv_available ? std::to_string(r.spirv_bytes) : "N/A") << " |\n";
    }
    if (!first_policy) {
        out << "\nBatches reuse the compiled shader. Host time covers submit and wait. GPU time comes from "
               "completed submission profiles when available. Both columns show microseconds per batch.\n\n"
            << "| Workload / policy | Size / depth | Items x dispatches | Runtime calls / helpers | "
               "Artifact bytes | Submit + wait us | GPU us |\n"
            << "|---|---:|---:|---:|---:|---:|---:|\n";
        for (const auto &r : results) {
            if (r.call_policy.empty()) continue;
            out << "| " << r.name << " / " << r.call_policy << " | " << r.size << " / " << r.depth << " | "
                << r.items_per_dispatch << " x " << r.dispatches_per_batch << " | " << r.runtime.calls << " / "
                << r.runtime.retained_functions << " | " << (r.artifact_bytes ? std::to_string(*r.artifact_bytes) : "N/A")
                << " | " << timing(r, "batch_submit_wait") << " | " << timing(r, "batch_gpu") << " |\n";
        }
    }
    out << "\n## Observations\n\n";
    std::map<std::string, const Result *> reference;
    for (const auto &r : results) {
        if (r.pair.empty()) continue;
        auto [i, inserted] = reference.emplace(r.pair, &r);
        if (inserted) continue;
        const auto &base = *i->second;
        out << "- " << r.pair << ": " << r.variant << " versus " << base.variant << " has "
            << static_cast<std::int64_t>(r.flat.nodes) - static_cast<std::int64_t>(base.flat.nodes)
            << " additional lowered nodes and "
            << static_cast<std::int64_t>(r.msl_bytes) - static_cast<std::int64_t>(base.msl_bytes)
            << " additional MSL bytes. Equal output: "
            << (r.equivalent_pair.value_or(false) ? "yes" : "not established") << ".\n";
    }
    out << "\nLocal-to-local initializers and stores are copy candidates, not proof of redundant work: value parameters and snapshots may require them. Source graph counts deduplicate shared Callable definitions by identity; lowered counts include every block and node. MSL text and SPIR-V words measure generated artifacts, not native machine-code size or process memory.\n\n"
        << "Use Release builds, the same compiler and options, and identical verified inputs for revision comparisons. Current-only pairs measure implementation and syntax costs; they do not quantify the old DSL's performance. The JSONL file preserves every timed sample and verification output. Native compiler and GPU limits can make a case unavailable; missing data must remain N/A.\n\n"
        << "Whether optimization is worthwhile requires reviewing the full Release results, especially the real-example cost and the paired deltas. This generated report supplies the evidence; it does not infer an optimization recommendation from copy counts alone.\n";
    if (!out) throw std::runtime_error{"failed to write report: " + path};
}

} // namespace runes::bench
