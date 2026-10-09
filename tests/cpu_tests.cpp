#include "artifact_snapshot.hpp"
#include "../src/backends/cpu/compiler.hpp"
#include <bit>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <limits>
#include <runes/compute.hpp>
#include <runes/cpu.hpp>
#include <runes/interpreter.hpp>
#include <runes/math.hpp>
#include <stdexcept>
#include <type_traits>
#include <vector>

using namespace runes;
using namespace runes::dsl;

template <class T> T check(std::expected<T, Error> value) {
    if (!value) throw std::runtime_error(value.error().describe());
    runes::tests::snapshot_result(*value);
    return std::move(*value);
}
void check(std::expected<void, Error> value) {
    if (!value) throw std::runtime_error(value.error().describe());
}
void require(bool condition, const char *message) {
    if (!condition) throw std::runtime_error(message);
}

std::vector<float> arithmetic(Device &device) {
    auto buffer = device.create_buffer<float>(257);
    auto scale = device.create_uniform(2.5f);
    Callable<float(float)> polynomial = [](Float x) { return x * x + 3.0f * x + 1.0f; };
    Kernel1D kernel = [scale, polynomial](BufferWrite<float> out) {
        UInt id = dispatch_id().x;
        Float x = cast<float>(id) / 257.0f;
        Var<float> y = 0.0f;
        for_(0u, 9u, 1u, [&](UInt i) {
            if_(i == 4u, [&] { continue_(); });
            y.store(y.load() + (polynomial(x) / cast<float>(i + 1u)));
        });
        Var<std::uint32_t> step = 0u;
        while_([&] { return step.load() < 3u; },
               [&] {
                   y.store(y.load() + (sin(x)));
                   step.store(step.load() + (1u));
               });
        out.write(id, y.load() * scale->value());
    };
    auto pipeline = check(device.compile(kernel));
    auto stream = check(device.default_stream());
    CommandEncoder commands;
    check(commands.dispatch(pipeline(buffer), 257u, 32u));
    auto result = check(commands.download(buffer));
    check(check(stream.submit(std::move(commands))).wait());
    return check(result.wait());
}

std::vector<std::uint32_t> barriers(Device &device) {
    auto output = device.create_buffer<std::uint32_t>(105);
    Kernel3D kernel = [](BufferWrite<std::uint32_t> out) {
        ThreadgroupArray<std::uint32_t, 24> shared;
        Array<std::uint32_t, 2> privates;
        const auto d = dispatch_id(), t = thread_id(), g = threadgroup_id();
        const auto extent = dispatch_size(), size = threadgroup_size();
        UInt index = (d.z * extent.y + d.y) * extent.x + d.x;
        UInt local = (t.z * size.y + t.y) * size.x + t.x;
        UInt saved = index + 13u;
        privates.write(0u, saved);
        shared.write(local, index + 1u);
        threadgroup_barrier();
        Var<std::uint32_t> sum = 0u;
        for_(size.x * size.y * size.z, [&](UInt i) {
            const auto x = i % size.x, y = i / size.x % size.y, z = i / (size.x * size.y);
            if_((g.x * size.x + x < extent.x) & (g.y * size.y + y < extent.y) & (g.z * size.z + z < extent.z),
                [&] { sum.store(sum.load() + (shared.read(i))); });
        });
        threadgroup_barrier();
        out.write(index, sum.load() + saved + privates.read(0u));
    };
    auto pipeline = check(device.compile(kernel));
    CommandEncoder commands;
    check(commands.dispatch(pipeline(output), {7, 5, 3}, {4, 3, 2}));
    auto result = check(commands.download(output));
    check(check(device.submit(std::move(commands))).wait());
    return check(result.wait());
}

void atomics(Device &device) {
    auto bins = device.create_buffer<std::uint32_t>(7);
    check(bins.upload(std::vector<std::uint32_t>(7, 0)));
    Kernel1D kernel = [](BufferReadWrite<std::uint32_t> bins) {
        (void)bins.atomic_fetch_add(dispatch_id().x % 7u, 1u);
    };
    auto pipeline = check(device.compile(kernel));
    CommandEncoder commands;
    check(commands.dispatch(pipeline(bins), 100003u, 32u));
    auto result = check(commands.download(bins));
    check(check(device.submit(std::move(commands))).wait());
    auto values = check(result.wait());
    for (unsigned i = 0; i < 7; ++i) require(values[i] == (100003u + 6u - i) / 7u, "CPU atomic increment lost updates");
}

void aliased_resources(Device &device) {
    Kernel1D kernel = [](BufferRead<std::uint32_t>, BufferReadWrite<std::uint32_t> input,
                         BufferWrite<std::uint32_t> output) {
        const auto id = dispatch_id().x;
        output.write(id, id);
        for_(4u, [&](UInt i) { output.write(id, input.read(id) + output.size() + i); });
    };
    const auto pipeline = check(device.compile(kernel));
    for (const unsigned count : {65u, 137u}) {
        for (const bool aliased : {false, true}) {
            auto buffer = device.create_buffer<std::uint32_t>(count);
            auto input = aliased ? buffer : device.create_buffer<std::uint32_t>(count);
            check(input.upload(std::vector<std::uint32_t>(count, 41u)));
            CommandEncoder commands;
            check(commands.dispatch(pipeline(buffer, input, buffer), count, 32u));
            check(check(device.submit(std::move(commands))).wait());
            const auto actual = check(buffer.download());
            for (unsigned i = 0; i < count; ++i)
                require(actual[i] == (aliased ? i + 4u * count + 6u : 41u + count + 3u),
                        "CPU resource specialization lost aliased writes or reused another dispatch's metadata");
        }
    }
}

void captured_resources(Device &device, unsigned count) {
    auto input = device.create_buffer<std::uint32_t>(count);
    auto output = device.create_buffer<std::uint32_t>(count);
    auto increment = device.create_uniform(3u);
    check(input.upload(std::vector<std::uint32_t>(count, 7u)));
    Kernel1D kernel = [input, increment](BufferWrite<std::uint32_t> out) {
        const auto id = dispatch_id().x;
        out.write(id, id);
        for_(4u, [&](UInt i) { out.write(id, input->read(id) + increment->value() + i); });
    };
    auto pipeline = check(device.compile(kernel));
    require((pipeline.generated_source().find("runes_cpu_specialized_") != std::string::npos) == (count <= 16384),
            "read-only buffer capture did not respect the bounded specialization budget");
    auto run = [&](const Buffer<std::uint32_t> &out, bool aliased, unsigned value, unsigned scale) {
        CommandEncoder commands;
        check(commands.dispatch(pipeline(out), count, 32u));
        check(check(device.submit(std::move(commands))).wait());
        const auto actual = check(out.download());
        for (unsigned i = 0; i < actual.size(); ++i)
            require(actual[i] == (aliased ? i + 4u * scale + 6u : value + scale + 3u),
                    "CPU capture specialization lost a buffer/uniform update or an aliased write");
    };
    run(output, false, 7u, 3u);
    run(input, true, 7u, 3u);
    check(input.upload(std::vector<std::uint32_t>(count, 9u)));
    check(increment.update(5u));
    run(output, false, 9u, 5u);
    pipeline = check(device.compile(kernel));
    run(output, false, 9u, 5u);
    run(input, true, 9u, 5u);
    check(input.upload(std::vector<std::uint32_t>(count, 9u)));
    run(output, false, 9u, 5u);
    auto oversized = device.create_buffer<std::uint32_t>(count + 1u);
    CommandEncoder invalid;
    check(invalid.dispatch(pipeline(oversized), count + 1u, 32u));
    const auto failed = check(device.submit(std::move(invalid))).wait();
    require(!failed && failed.error().code == ErrorCode::out_of_bounds,
            "CPU frozen capture omitted its dynamic index bounds check");
}

template <unsigned words> void independent_arrays(Device &device) {
    Kernel1D kernel = [](BufferWrite<uint2> output) {
        Array<std::uint32_t, words> scratch;
        const auto id = dispatch_id().x, index = id % words;
        const auto initial = scratch.read(index);
        scratch.write(index, id + 17u);
        output.write(id, make_uint2(initial, scratch.read(index)));
    };
    const auto pipeline = check(device.compile(kernel));
    auto out = device.create_buffer<uint2>(137);
    for (const unsigned group : {1u, 32u, 64u}) {
        CommandEncoder commands;
        check(commands.dispatch(pipeline(out), 137u, group));
        check(check(device.submit(std::move(commands))).wait());
        const auto actual = check(out.download());
        for (unsigned i = 0; i < actual.size(); ++i)
            require(actual[i][0] == 0u && actual[i][1] == i + 17u,
                    "independent private arrays lost zero initialization or leaked across lanes");
    }
}

void compilation_cache() {
    const auto directory =
        std::filesystem::temp_directory_path() /
        ("runes-cpu-test-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    struct Cleanup {
        std::filesystem::path path;
        ~Cleanup() {
            std::error_code e;
            std::filesystem::remove_all(path, e);
        }
    } cleanup{directory};
    auto statistics = std::make_shared<cpu::CompilationStatistics>();
    std::string first_source;
    auto run = [&](float increment, bool fast_math = false, bool expect_cached = false) {
        auto device =
            check(cpu::create_device({.worker_threads = 2, .cache_directory = directory, .statistics = statistics}));
        Kernel1D kernel = [increment](BufferWrite<float> out) { out.write(0u, increment); };
        ir::CompilationDiagnostics diagnostics;
        auto pipeline = check(device.compile(kernel, {.fast_math = fast_math, .diagnostics = &diagnostics}));
        require(diagnostics.cpu_object_cache_hit == expect_cached && diagnostics.llvm_lowering_ms &&
                    diagnostics.cpu_object_cache_lookup_ms && diagnostics.native_codegen_and_link_ms &&
                    diagnostics.llvm_optimization_ms.has_value() != expect_cached,
                "CPU cache diagnostics do not describe the current compile request");
        if (increment == 3.0f) {
            if (first_source.empty())
                first_source = pipeline.generated_source();
            else
                require(first_source == pipeline.generated_source(), "object cache lost optimized LLVM diagnostics");
        }
        auto out = device.create_buffer<float>(1);
        CommandEncoder commands;
        check(commands.dispatch(pipeline(out), 1u));
        check(check(device.submit(std::move(commands))).wait());
        require(check(out.download())[0] == increment, "cache reused a stale kernel");
    };
    run(3.0f);
    const auto compiled = statistics->compilations.load();
    require(compiled > 0 && statistics->cache_hits == 0, "cold compilation did not compile");
    run(3.0f, false, true);
    require(statistics->compilations == compiled && statistics->cache_hits > 0,
            "persistent cache did not hit across devices");
    run(4.0f);
    require(statistics->compilations > compiled, "changed IR did not invalidate cache");
    const auto strict = statistics->compilations.load();
    run(4.0f, true);
    require(statistics->compilations > strict, "compiler options did not invalidate cache");
    for (const auto &entry : std::filesystem::directory_iterator(directory)) {
        std::ofstream corrupt(entry.path(), std::ios::binary | std::ios::trunc);
        corrupt << "truncated object";
    }
    const auto before = statistics->compilations.load();
    run(3.0f);
    require(statistics->compilations > before, "corrupt cache entry was not recompiled");
    const auto repaired = statistics->compilations.load();
    run(3.0f, false, true);
    require(statistics->compilations == repaired, "repaired cache object was not persisted");

    auto captured = [&](float value, bool expect_cached) {
        auto device = check(cpu::create_device({.worker_threads = 2, .cache_directory = directory}));
        auto input = device.create_buffer<float>(1);
        check(input.upload(std::vector<float>{value}));
        Kernel1D kernel = [input](BufferWrite<float> out) { out.write(0u, input->read(0u)); };
        ir::CompilationDiagnostics diagnostics;
        const auto pipeline = check(device.compile(kernel, {.diagnostics = &diagnostics}));
        require(diagnostics.cpu_object_cache_hit == expect_cached,
                "CPU object cache ignored captured data or failed to reuse matching data");
        auto output = device.create_buffer<float>(1);
        CommandEncoder commands;
        check(commands.dispatch(pipeline(output), 1u));
        check(check(device.submit(std::move(commands))).wait());
        require(check(output.download())[0] == value, "CPU cached specialization reused stale captured data");
    };
    captured(3.f, false);
    captured(3.f, true);
    captured(4.f, false);
    captured(4.f, true);
}

template <class Integer>
void numeric_casts(Device &device, const std::vector<float> &values, const std::vector<Integer> &expected) {
    Kernel1D kernel = [](BufferRead<float> input, BufferWrite<Integer> output) {
        const auto i = dispatch_id().x;
        output.write(i, cast<Integer>(input.read(i)));
    };
    auto pipeline = check(device.compile(kernel));
    auto input = check(device.create_buffer<float>(values));
    auto output = device.create_buffer<Integer>(values.size());
    CommandEncoder commands;
    check(commands.dispatch(pipeline(input, output), std::uint32_t(values.size())));
    check(check(device.submit(std::move(commands))).wait());
    require(check(output.download()) == expected, "CPU numeric cast changed truncation or boundary values");
#ifndef NDEBUG
    const auto upper = std::is_signed_v<Integer> ? 2147483648.f : 4294967296.f;
    const auto lower = std::is_signed_v<Integer> ? -2147483904.f : -1.f;
    for (const auto value :
         {upper, lower, std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN()}) {
        auto bad_input = check(device.create_buffer<float>(std::vector<float>{value}));
        auto bad_output = device.create_buffer<Integer>(1);
        CommandEncoder bad_commands;
        check(bad_commands.dispatch(pipeline(bad_input, bad_output), 1u));
        auto status = check(device.submit(std::move(bad_commands))).wait();
        require(!status && status.error().code == ErrorCode::execution_failed,
                "Debug CPU build did not diagnose an invalid numeric cast");
    }
#endif
}

void numeric_division(Device &device) {
    Kernel1D kernel = [](BufferRead<int2> input, BufferWrite<std::int32_t> output) {
        const auto i = dispatch_id().x;
        const auto pair = input.read(i);
        const auto a = extract<0>(pair), b = extract<1>(pair);
        output.write(i * 2u, a / b);
        output.write(i * 2u + 1u, a % b);
    };
    auto pipeline = check(device.compile(kernel));
    auto input = check(device.create_buffer<int2>(std::vector<int2>{{-17, 4}, {17, -4}, {-8, -2}}));
    auto output = device.create_buffer<std::int32_t>(6);
    CommandEncoder commands;
    check(commands.dispatch(pipeline(input, output), 3u));
    check(check(device.submit(std::move(commands))).wait());
    require(check(output.download()) == std::vector<std::int32_t>({-4, -1, -4, 1, 4, 0}),
            "CPU signed division or remainder changed");
#ifndef NDEBUG
    for (const auto pair : {int2{1, 0}, int2{std::numeric_limits<std::int32_t>::min(), -1}}) {
        auto bad_input = check(device.create_buffer<int2>(std::vector<int2>{pair}));
        auto bad_output = device.create_buffer<std::int32_t>(2);
        CommandEncoder bad_commands;
        check(bad_commands.dispatch(pipeline(bad_input, bad_output), 1u));
        auto status = check(device.submit(std::move(bad_commands))).wait();
        require(!status && status.error().code == ErrorCode::execution_failed,
                "Debug CPU build did not diagnose an invalid integer division");
    }
#endif
}

void loop_budget(Device &device) {
    for (const auto used : {0u, 999968u, 999976u}) {
        auto output = device.create_buffer<std::uint32_t>(2);
        check(output.upload(std::vector<std::uint32_t>(2, 0u)));
        Kernel1D kernel = [used](BufferWrite<std::uint32_t> out) {
            for_(used, [](UInt) {});
            for_(32u, [&](UInt i) {
                if_(i == 4u, [&] { continue_(); });
                out.write(0u, i + 1u);
            });
            out.write(1u, 99u);
        };
        auto pipeline = check(device.compile(kernel));
        CommandEncoder commands;
        check(commands.dispatch(pipeline(output), 1u));
        const auto status = check(device.submit(std::move(commands))).wait();
        const bool fits = used <= 999968u;
        require(bool(status) == fits, "CPU fixed loop changed the iteration budget boundary");
        if (!fits)
            require(status.error().code == ErrorCode::execution_failed,
                    "CPU fixed loop reported the wrong budget failure");
        require(check(output.download()) == std::vector<std::uint32_t>{fits ? 32u : 24u, fits ? 99u : 0u},
                "CPU budget failure changed the completed prefix or skipped a continue");
    }
    Kernel1D breaks = [](BufferWrite<std::uint32_t> out) {
        for_(999968u, [](UInt) {});
        for_(32u, [&](UInt i) { if_(i == 2u, [&] { break_(); }); });
        for_(29u, [&](UInt i) { out.write(0u, i + 1u); });
    };
    auto output = device.create_buffer<std::uint32_t>(1);
    auto pipeline = check(device.compile(breaks));
    CommandEncoder commands;
    check(commands.dispatch(pipeline(output), 1u));
    check(check(device.submit(std::move(commands))).wait());
    require(check(output.download())[0] == 29u, "CPU early break reserved iterations that did not execute");
}

void captured_padding() {
    const auto directory =
        std::filesystem::temp_directory_path() /
        ("runes-cpu-padding-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    struct Cleanup {
        std::filesystem::path path;
        ~Cleanup() {
            std::error_code error;
            std::filesystem::remove_all(path, error);
        }
    } cleanup{directory};
    std::string first_source;
    for (const unsigned padding : {0x35u, 0x79u}) {
        auto device = check(cpu::create_device({.worker_threads = 1, .cache_directory = directory}));
        std::array<float3, 2> values{{{1.f, 2.f, 3.f}, {4.f, 5.f, 6.f}}};
        for (auto &value : values)
            std::fill_n(reinterpret_cast<std::byte *>(&value) + 12, 4, static_cast<std::byte>(padding));
        auto input = check(device.create_buffer<float3>(std::span{values}));
        auto output = device.create_buffer<float3>(values.size());
        Kernel1D kernel = [input](BufferWrite<float3> out) {
            out.write(dispatch_id().x, input->read(dispatch_id().x));
        };
        ir::CompilationDiagnostics diagnostics;
        auto pipeline = check(device.compile(kernel, {.diagnostics = &diagnostics}));
        require(diagnostics.cpu_object_cache_hit == (padding == 0x79u),
                "CPU capture cache identity included unobservable vector padding");
        if (first_source.empty())
            first_source = std::string{pipeline.generated_source()};
        else
            require(pipeline.generated_source() == first_source,
                    "CPU vector padding changed the canonical generated source");
        auto run = [&] {
            CommandEncoder commands;
            check(commands.dispatch(pipeline(output), static_cast<unsigned>(values.size())));
            check(check(device.submit(std::move(commands))).wait());
            require(check(output.download()) == std::vector<float3>{values.begin(), values.end()},
                    "CPU capture normalization changed observable vector fields");
        };
        run();
        values[0][0] = 9.f;
        check(input.upload(std::span<const float3>{values}));
        run();
    }
}

void snapshot_lowering() {
    if (!std::getenv("RUNES_ARTIFACT_SNAPSHOT_DIR")) return;
    Kernel1D arithmetic = [](BufferWrite<std::uint32_t> out) { // Preserve fixture source locations.
        out.write(dispatch_id().x, dispatch_id().x * 3u + 1u);
    };
    Kernel1D flat = [](BufferWrite<std::uint32_t> out) {
        ThreadgroupArray<std::uint32_t, 32> shared;
        Array<std::uint32_t, 2> privates;
        UInt saved = dispatch_id().x + 7u;
        privates.write(0u, saved);
        shared.write(thread_id().x, saved);
        threadgroup_barrier();
        out.write(dispatch_id().x, privates.read(0u) + shared.read(thread_id().x));
    };
    Kernel1D nested = [](BufferWrite<std::uint32_t> out) {
        ThreadgroupArray<std::uint32_t, 32> shared;
        for_(3u, [&](UInt i) {
            shared.write(thread_id().x, dispatch_id().x + i);
            threadgroup_barrier();
            out.write(dispatch_id().x, shared.read(thread_id().x));
            threadgroup_barrier();
        });
    };
    for (const auto *function : {&arithmetic.ir_function(), &flat.ir_function(), &nested.ir_function()}) {
        runes::tests::artifact_snapshot("ir", std::to_string(ir::stable_hash(*function)) + "\n" + ir::dump(*function));
        for (const bool fast_math : {false, true})
            (void)check(cpu::internal::compile(*function, {.fast_math = fast_math}, {}));
    }
}

void strict_math(Device &device) {
    const auto tiny = std::numeric_limits<float>::denorm_min();
    const auto infinity = std::numeric_limits<float>::infinity();
    const auto nan = std::numeric_limits<float>::quiet_NaN();
    const auto maximum = std::numeric_limits<float>::max();
    const std::array values{float3{0.f, -0.f, 0.f},         float3{-0.f, -0.f, -0.f},
                            float3{tiny, -tiny, tiny},      float3{infinity, infinity, 0.f},
                            float3{-1.f, nan, 1.f},         float3{0x1.000002p0f, 0x1.000002p0f, -0x1.000004p0f},
                            float3{maximum, 2.f, -maximum}, float3{1.234f, .999f, -1.f}};
    const auto input = check(device.create_buffer<float3>(std::span{values}));
    auto output = device.create_buffer<float3>(values.size());
    Kernel1D kernel = [](BufferRead<float3> input, BufferWrite<float3> output) {
        const auto i = dispatch_id().x;
        const auto value = input.read(i);
        const auto x = extract<0>(value), y = extract<1>(value), z = extract<2>(value);
        output.write(i, make_float3(sqrt(x), floor(y), fma(x, y, z)));
    };
    const auto pipeline = check(device.compile(kernel, {.fast_math = false}));
    CommandEncoder commands;
    check(commands.dispatch(pipeline(input, output), static_cast<unsigned>(values.size())));
    check(check(device.submit(std::move(commands))).wait());
    const auto actual = check(output.download());
    for (unsigned i = 0; i < values.size(); ++i) {
        const auto &v = values[i];
        const float3 expected{std::sqrt(v[0]), std::floor(v[1]), std::fma(v[0], v[1], v[2])};
        for (unsigned lane = 0; lane < 3; ++lane)
            require(std::isnan(expected[lane])
                        ? std::isnan(actual[i][lane])
                        : std::bit_cast<std::uint32_t>(actual[i][lane]) == std::bit_cast<std::uint32_t>(expected[lane]),
                    "strict CPU math changed signed zero, subnormal or fused rounding");
    }
}

int main() {
    try {
        snapshot_lowering();
        auto reference = interpreter::create_device();
        auto cpu = check(cpu::create_device({.worker_threads = 4}));
        auto expected = arithmetic(reference), actual = arithmetic(cpu);
        for (std::size_t i = 0; i < actual.size(); ++i)
            require(std::abs(actual[i] - expected[i]) < 2e-5f, "LLVM arithmetic differs from Interpreter");
        require(barriers(cpu) == barriers(reference), "CPU barrier/private/shared state differs from Interpreter");
        atomics(cpu);
        aliased_resources(cpu);
        captured_resources(cpu, 65);
        captured_resources(cpu, 20000);
        independent_arrays<13>(cpu);
        independent_arrays<2049>(cpu);
        compilation_cache();
        numeric_casts<std::uint32_t>(cpu, {-.75f, 0.f, 1.75f, 4294967040.f}, {0u, 0u, 1u, 0xffffff00u});
        numeric_casts<std::int32_t>(cpu, {-2147483648.f, -1.75f, 0.f, 2147483520.f},
                                    {std::numeric_limits<std::int32_t>::min(), -1, 0, 2147483520});
        numeric_division(cpu);
        strict_math(cpu);
        loop_budget(cpu);
        captured_padding();
        auto output = cpu.create_buffer<std::uint32_t>(65);
        Kernel1D invalid = [](BufferWrite<std::uint32_t> out) { out.write(dispatch_id().x + 65u, def(1u)); };
        auto bad_pipeline = check(cpu.compile(invalid));
        CommandEncoder commands;
        check(commands.dispatch(bad_pipeline(output), 1u));
        auto submission = check(check(cpu.default_stream()).submit(std::move(commands)));
        auto failed = submission.wait();
        require(!failed && failed.error().code == ErrorCode::out_of_bounds, "CPU bounds check missing");
        std::cout << "LLVM CPU arithmetic, partial groups and bounds checks passed\n";
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
