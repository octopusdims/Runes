#include <runes/algorithms.hpp>
#include <runes/math.hpp>
#ifdef RUNES_BENCH_CPU
#include <runes/backends/cpu.hpp>
#endif
#ifdef RUNES_BENCH_VULKAN
#include <runes/backends/vulkan.hpp>
#endif
#include <bit>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <string>
#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#include <psapi.h>
#endif

using namespace runes;
using namespace runes::algorithms;
using Clock = std::chrono::steady_clock;
template<class T> T take(std::expected<T, Error> x) {
    if (!x) throw std::runtime_error(x.error().describe());
    return std::move(*x);
}
void take(std::expected<void, Error> x) { if (!x) throw std::runtime_error(x.error().describe()); }
double milliseconds(Clock::duration d) { return std::chrono::duration<double,std::milli>(d).count(); }
int main(int argc, char **argv) {
    try {
        const std::string backend = argc > 1 ? argv[1] : "cpu";
        const std::size_t count = argc > 2 ? std::stoull(argv[2]) : 4 * 1024 * 1024;
        if (!count || count > UINT32_MAX) throw std::invalid_argument("invalid benchmark length");
        Device device;
#ifdef RUNES_BENCH_CPU
        if (backend == "cpu") device = take(cpu::create_device({.worker_threads = 4,
            .cache_directory = argc > 3 ? argv[3] : ""}));
#endif
#ifdef RUNES_BENCH_VULKAN
        if (backend == "vulkan") device = take(vulkan::create_device());
#endif
        if (!device.valid()) throw std::invalid_argument("backend was not built");
        std::vector<float3> values(count);
        for (std::size_t i=0; i<count; ++i)
            values[i] = {float(i % 997 + 1), float(i % 313 + 1), float(i % 97 + 1)};
        auto input = take(device.create_buffer<float3>(std::span{values}));
        auto directions = device.create_buffer<float3>(count), reference_directions = device.create_buffer<float3>(count);
        auto brightness = device.create_buffer<float>(count), reference_brightness = device.create_buffer<float>(count);
        const auto project = [](dsl::Float3 v) { return dsl::normalize_safe(v, 1e-30f); };
        const auto luma = [](dsl::Float3 v) { return dsl::dot(v, dsl::Float3{float3{.2126f,.7152f,.0722f}}); };
        auto start = Clock::now();
        auto ref1 = take(prepare_map(device, std::tuple{read_view(input)}, std::tuple{write_view(reference_directions)},
            [=](dsl::Float3 v) { return std::tuple{project(v)}; }));
        auto ref2 = take(prepare_map(device, std::tuple{read_view(input)}, std::tuple{write_view(reference_brightness)},
            [=](dsl::Float3 v) { return std::tuple{luma(project(v))}; }));
        const auto reference_prepare = milliseconds(Clock::now()-start);
        start = Clock::now();
        auto fused = take(prepare_map(device, std::tuple{read_view(input)},
            std::tuple{write_view(directions),write_view(brightness)},
            [=](dsl::Float3 v) { const auto n=project(v); return std::tuple{n,luma(n)}; }));
        const auto candidate_prepare = milliseconds(Clock::now()-start);
        auto prepare_again = [&](bool candidate) {
            const auto begin = Clock::now();
            if (candidate) {
                fused = take(prepare_map(device, std::tuple{read_view(input)},
                    std::tuple{write_view(directions), write_view(brightness)},
                    [=](dsl::Float3 value) { const auto n=project(value); return std::tuple{n,luma(n)}; }));
            } else {
                ref1 = take(prepare_map(device, std::tuple{read_view(input)}, std::tuple{write_view(reference_directions)},
                    [=](dsl::Float3 value) { return std::tuple{project(value)}; }));
                ref2 = take(prepare_map(device, std::tuple{read_view(input)}, std::tuple{write_view(reference_brightness)},
                    [=](dsl::Float3 value) { return std::tuple{luma(project(value))}; }));
            }
            return milliseconds(Clock::now()-begin);
        };
        auto execute = [&](bool candidate) {
            CommandEncoder commands;
            if (candidate) take(fused.encode(commands));
            else { take(ref1.encode(commands)); take(ref2.encode(commands)); }
            auto begin = Clock::now();
            auto submitted = take(device.submit(std::move(commands)));
            take(submitted.wait());
            const auto wall = milliseconds(Clock::now()-begin);
            return std::pair{wall,take(submitted.profile()).gpu_ms};
        };
        execute(false); execute(true);
        const auto a=take(directions.download()), b=take(reference_directions.download());
        const auto c=take(brightness.download()), d=take(reference_brightness.download());
        for (std::size_t i=0; i<count; ++i) {
            for (unsigned k=0; k<3; ++k)
                if (std::bit_cast<unsigned>(a[i][k]) != std::bit_cast<unsigned>(b[i][k]))
                    throw std::runtime_error("direction parity failed");
            if (std::bit_cast<unsigned>(c[i]) != std::bit_cast<unsigned>(d[i]))
                throw std::runtime_error("luminance parity failed");
        }
        std::cout << std::setprecision(10) << "{\"backend\":" << std::quoted(backend)
            << ",\"device\":" << std::quoted(device.name()) << ",\"elements\":" << count
            << ",\"threads\":4,\"reference_dispatches\":2,\"candidate_dispatches\":1"
            << ",\"intermediate_buffer_bytes\":0,\"resident_device_bytes\":" << count*56
            << ",\"reference_prepare_ms\":" << reference_prepare << ",\"candidate_prepare_ms\":" << candidate_prepare
            << ",\"strict_parity\":true,\"samples\":[";
        bool comma=false;
        for (unsigned round=0; round<2; ++round) {
            prepare_again(false); prepare_again(true);
            execute(false); execute(true);
            for (unsigned sample=0; sample<7; ++sample)
                for (unsigned position=0; position<2; ++position) {
                    const bool candidate=(sample+position)%2 != 0;
                    const auto preparation=prepare_again(candidate);
                    const auto [wall,gpu]=execute(candidate);
                    if (comma) std::cout << ',';
                    comma=true;
                    std::cout << "{\"round\":" << round << ",\"sample\":" << sample
                        << ",\"candidate\":" << (candidate?"true":"false") << ",\"prepare_ms\":" << preparation
                        << ",\"wall_ms\":" << wall << ",\"elements_per_second\":" << count/(wall*.001);
                    if(gpu) std::cout << ",\"gpu_ms\":" << *gpu;
                    std::cout << '}';
                }
        }
        std::cout << ']';
#ifdef _WIN32
        PROCESS_MEMORY_COUNTERS counters{};
        if(GetProcessMemoryInfo(GetCurrentProcess(), &counters, sizeof(counters)))
            std::cout << ",\"peak_working_set_bytes\":" << counters.PeakWorkingSetSize;
#endif
        std::cout << "}\n";
    } catch(const std::exception &e) { std::cerr << e.what() << '\n'; return 1; }
}
