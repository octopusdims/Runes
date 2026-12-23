#include "dsl_cost_cases.hpp"
#include <cstdlib>
#include <filesystem>
#include <iostream>

#ifndef RUNES_BENCH_REVISION
#define RUNES_BENCH_REVISION "unreported"
#endif
#ifndef RUNES_BENCH_SOURCE_DIRTY
#define RUNES_BENCH_SOURCE_DIRTY "unreported"
#endif
#ifndef RUNES_BENCH_COMPILER
#define RUNES_BENCH_COMPILER "unreported"
#endif
#ifndef RUNES_BENCH_BUILD_TYPE
#define RUNES_BENCH_BUILD_TYPE "unreported"
#endif

namespace runes::bench {
std::uint64_t consumed_results{};

template <typename Operation> Samples measure(const Options &options, Operation operation) {
    Samples result;
    for (unsigned i = 0; i < options.warmups + options.samples; ++i) {
        const auto start = Clock::now();
        auto retained = operation();
        const auto elapsed = microseconds(Clock::now() - start);
        // Retain returned artifacts until after the timestamp. Destruction and
        // report formatting are outside each measured API call.
        consumed_results += retained.size();
        if (i >= options.warmups) result.us.push_back(elapsed);
    }
    return result;
}

Result run(const Workload &workload, const Options &options, const Device &device,
           std::map<std::string, std::vector<double>> &references) {
    auto fixture = workload.prepare(device);
    auto program = fixture.construct();
    if (options.trial_auto && program.policy == CallPolicy::Auto) {
        program.auto_profile = ir::AutoCallProfile::scalar_arithmetic;
        program.flat = {finalize(program).front().function};
    }
    Result row;
    row.name = workload.name;
    row.variant = workload.variant;
    if (program.policy) row.call_policy = row.variant;
    row.pair = workload.pair;
    row.size = workload.size;
    row.depth = workload.depth;
    row.device = device.name();
    row.backend = options.backend;
    row.callable_setup_us = fixture.callable_setup_us;
    row.source = count_source(program);
    row.flat = count_flat(program);
    row.verification = program.verify(device);
    if (!row.pair.empty()) {
        auto [i, inserted] = references.emplace(row.pair, row.verification.actual);
        if (!inserted) {
            row.equivalent_pair = equal_outputs(i->second, row.verification.actual);
            if (!*row.equivalent_pair) throw std::runtime_error{"equivalent pair changed outputs: " + row.pair};
        }
    }
    if (!options.policy_batches) {
        for (unsigned i = 0; i < options.warmups + options.samples; ++i) {
            auto recorded = fixture.construct();
            if (i >= options.warmups) row.timings["construction"].us.push_back(recorded.construction_us);
        }
        row.timings["finalize_inclusive"] = measure(options, [&] { return finalize(program); });
        row.timings["compiler_prepare_api"] = measure(options, [&] { return prepare(program); });
    }
    for (const auto &entry : prepare(program)) {
        count_function(*entry.function, row.prepared);
        if (!entry.translation) continue;
        for (const auto &source : entry.translation->expansion_sources) {
            for (const auto &decision : source.decisions) {
                ++row.call_reasons[decision.reason];
                if (decision.retained)
                    ++row.retained_decisions;
                else
                    ++row.inline_decisions;
            }
        }
    }
    row.msl_bytes = msl(program).size();
    if (!options.policy_batches) row.timings["msl_api"] = measure(options, [&] { return msl(program); });
#ifdef RUNES_BENCH_SPIRV
    row.spirv_available = true;
    for (const auto &artifact : spirv(program)) {
        row.spirv_bytes += artifact.words.size() * sizeof(std::uint32_t);
        row.spirv_assembly_bytes += artifact.assembly.size();
    }
    if (!options.policy_batches) row.timings["spirv_api"] = measure(options, [&] { return spirv(program); });
#endif
    row.codegen_validation = true;
    if (program.measure_dispatch) program.measure_dispatch(device, options, row);
    if (options.policy_batches) {
        row.cache_status = "dispatch only, existing device";
        return row;
    }
#ifdef RUNES_BENCH_GRAPHICS
    if ((options.backend == "interpreter" || options.backend == "cpu") && program.layout) {
        row.cache_status = "not_applicable: host backend has no graphics pipeline compiler";
        return row;
    }
#endif
    // A released wrapper no longer implies a compiler miss. Time the first
    // compile on a new device, then the two common reuse lifetimes separately.
    // Device creation, fixture allocation and recording are outside the timer.
    row.cache_status = "fresh device / released wrapper / retained wrapper, driver caches uncontrolled";
    for (unsigned i = 0; i < options.first_samples; ++i) {
        auto fresh = create_device(options.backend);
        auto fixture = workload.prepare(fresh);
        auto cold = fixture.construct();
        auto compiled = cold.compile(fresh);
        row.timings["device_first_compile_api"].us.push_back(compiled.us);
    }
    auto warm = create_device(options.backend);
    auto fixture_for_reuse = workload.prepare(warm);
    auto reuse = fixture_for_reuse.construct();
    for (unsigned i = 0; i < options.warmups + options.samples; ++i) {
        auto compiled = reuse.compile(warm);
        if (i >= options.warmups) row.timings["released_compile_api"].us.push_back(compiled.us);
    }
    auto retained = reuse.compile(warm);
    for (unsigned i = 0; i < options.warmups + options.samples; ++i) {
        auto compiled = reuse.compile(warm);
        if (i >= options.warmups) row.timings["retained_compile_api"].us.push_back(compiled.us);
    }
    return row;
}

Options arguments(int argc, char **argv) {
    Options result;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto value = [&] {
            if (++i >= argc) throw std::runtime_error{"missing value for " + arg};
            return std::string{argv[i]};
        };
        if (arg == "--backend")
            result.backend = value();
        else if (arg == "--output")
            result.output = value();
        else if (arg == "--filter")
            result.filter = value();
        else if (arg == "--cpu")
            result.cpu = value();
        else if (arg == "--driver")
            result.driver = value();
        else if (arg == "--environment")
            result.environment = value();
        else if (arg == "--smoke")
            result.smoke = true;
        else if (arg == "--policy-batches")
            result.policy_batches = true;
        else if (arg == "--trial-auto")
            result.trial_auto = true;
        else if (arg == "--help") {
            std::cout << "runes-dsl-benchmark [--backend interpreter|cpu|vulkan|metal] [--smoke]\n"
                         "  --output PREFIX  Write PREFIX.jsonl and PREFIX.md (default dsl-cost)\n"
                         "  --filter TEXT    Select matching workload names\n"
                         "  --policy-batches  Only verify and time call-policy dispatches on one device\n"
                         "  --trial-auto      Test experimental arithmetic retention in --policy-batches\n"
                         "  --cpu TEXT       Record CPU model; defaults to unspecified\n"
                         "  --driver TEXT    Record driver version; defaults to unreported\n"
                         "  --environment TEXT  Record OS version and run conditions\n"
                         "Default: 3 warmups, 30 samples, 7 fresh-device measurements.\n"
                         "Smoke: reduced sizes, 1 warmup, 2 samples and 2 fresh devices. Only call_policy times dispatch batches.\n";
            std::exit(0);
        } else
            throw std::runtime_error{"unknown argument: " + arg};
    }
    if (result.smoke) {
        result.warmups = 1;
        result.samples = 2;
        result.first_samples = 2;
    }
    if (result.policy_batches) result.first_samples = 0;
    if (result.trial_auto && !result.policy_batches) throw std::runtime_error{"--trial-auto requires --policy-batches"};
    return result;
}

std::string platform() {
#ifdef _WIN32
    return "Windows";
#elif defined(__APPLE__)
    return "macOS";
#elif defined(__linux__)
    return "Linux";
#else
    return "unknown";
#endif
}

void metadata(std::ostream &out, const Options &options, const Device &device, std::int64_t started) {
    out << "{\"type\":\"metadata\",\"schema\":2,\"source_revision\":" << json_string(RUNES_BENCH_REVISION)
        << ",\"source_dirty_at_configure\":" << json_string(RUNES_BENCH_SOURCE_DIRTY)
        << ",\"run_started_unix_seconds\":" << started << ",\"environment\":" << json_string(options.environment)
        << ",\"compiler\":" << json_string(RUNES_BENCH_COMPILER)
        << ",\"build_type\":" << json_string(RUNES_BENCH_BUILD_TYPE)
#ifdef NDEBUG
        << ",\"ndebug\":true"
#else
        << ",\"ndebug\":false"
#endif
        << ",\"platform\":" << json_string(platform()) << ",\"backend\":" << json_string(options.backend)
        << ",\"device\":" << json_string(device.name()) << ",\"cpu\":" << json_string(options.cpu)
        << ",\"driver\":" << json_string(options.driver) << ",\"fast_math\":false"
        << ",\"warmups\":" << options.warmups << ",\"samples\":" << options.samples
        << ",\"first_compile_samples\":" << options.first_samples << ",\"smoke\":" << (options.smoke ? "true" : "false")
        << ",\"policy_batches\":" << (options.policy_batches ? "true" : "false")
        << ",\"trial_auto\":" << (options.trial_auto ? "true" : "false")
        << ",\"time_unit\":\"microseconds\",\"driver_cache\":\"uncontrolled\","
           "\"construction_scope\":\"complete factory including local Callable definitions; compute and graphics record and validate their source graphs; prebuilt synthetic Callable setup reported separately\","
           "\"finalize_scope\":\"source validation gate plus lowering plus IR validation; published immutable graphs reuse source validation; generic inspection expansion is outside construction for all stages\","
           "\"codegen_scope\":\"complete APIs including validation, bindings, assembly/disassembly as applicable\","
           "\"native_scope\":\"Complete Device compile API. call_policy also measures separate execution batches\"}\n";
}
} // namespace runes::bench

int main(int argc, char **argv) {
    using namespace runes::bench;
    try {
        const auto options = arguments(argc, argv);
        const auto started =
            std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::now().time_since_epoch())
                .count();
        auto device = create_device(options.backend);
        const auto parent = std::filesystem::path{options.output}.parent_path();
        if (!parent.empty()) std::filesystem::create_directories(parent);
        std::ofstream raw{options.output + ".jsonl"};
        if (!raw) throw std::runtime_error{"cannot open output JSONL"};
        metadata(raw, options, device, started);
        raw.flush();
        std::vector<Result> results;
        std::map<std::string, std::vector<double>> references;
        for (const auto &workload : workloads(options.smoke)) {
            if (options.policy_batches && !workload.name.starts_with("call_policy_")) continue;
            if (!options.filter.empty() && workload.name.find(options.filter) == std::string::npos) continue;
            std::cerr << "[dsl-cost] " << workload.name << '/' << workload.variant << " size=" << workload.size
                      << " depth=" << workload.depth << '\n';
            auto row = run(workload, options, device, references);
            write_result(raw, row);
            raw.flush();
            if (!raw) throw std::runtime_error{"failed to write JSONL"};
            results.push_back(std::move(row));
        }
        if (results.empty()) throw std::runtime_error{"filter did not select any workloads"};
        std::ostringstream report_metadata;
        if (options.policy_batches)
            report_metadata << "Dispatch batches only. Auto profile "
                            << (options.trial_auto ? "experimental scalar arithmetic" : "runtime default") << ".\n\n";
        report_metadata << "Backend: " << options.backend << "; device: " << device.name()
                        << "; platform: " << platform() << "; CPU: " << options.cpu << "; driver: " << options.driver
                        << ". Environment: " << options.environment << ". Started (Unix seconds): " << started
                        << ".\n\nCompiler: " << RUNES_BENCH_COMPILER << "; build: " << RUNES_BENCH_BUILD_TYPE
                        << "; source dirty at configure: " << RUNES_BENCH_SOURCE_DIRTY
                        << "; fast_math: false. Warmups: " << options.warmups << "; samples: " << options.samples
                        << "; First compile samples: " << options.first_samples << '.';
        write_report(options.output + ".md", results, RUNES_BENCH_REVISION, options.smoke, report_metadata.str());
        std::cout << results.size() << " workloads verified and measured; " << options.output << ".jsonl and "
                  << options.output << ".md\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "dsl-cost: " << e.what() << '\n';
        return 1;
    }
}
