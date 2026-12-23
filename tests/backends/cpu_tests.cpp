#include "../common/recording.hpp"
#include <runes/runtime/diagnostics.hpp>
#include "../common/cpu_test_device.hpp"
#include "../common/artifact_snapshot.hpp"
#include "backends/cpu/compiler.hpp"
#include <bit>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <limits>
#include <runes/compute.hpp>
#include <runes/backends/cpu.hpp>
#include <runes/backends/interpreter.hpp>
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
        set_block_size(32);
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
    check(commands.dispatch(pipeline(buffer), 257u));
    auto result = check(commands.download(buffer));
    check(check(stream.submit(std::move(commands))).wait());
    return check(result.wait());
}

std::vector<std::uint32_t> barriers(Device &device) {
    auto output = device.create_buffer<std::uint32_t>(105);
    Kernel3D kernel = [](BufferWrite<std::uint32_t> out) {
        set_block_size(4, 3, 2);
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
    check(commands.dispatch(pipeline(output), {7, 5, 3}));
    auto result = check(commands.download(output));
    check(check(device.submit(std::move(commands))).wait());
    return check(result.wait());
}

void atomics(Device &device) {
    auto bins = device.create_buffer<std::uint32_t>(7);
    check(bins.upload(std::vector<std::uint32_t>(7, 0)));
    Kernel1D kernel = [](BufferReadWrite<std::uint32_t> bins) {
        set_block_size(32);
        (void)bins.atomic_fetch_add(dispatch_id().x % 7u, 1u);
    };
    auto pipeline = check(device.compile(kernel));
    CommandEncoder commands;
    check(commands.dispatch(pipeline(bins), 100003u));
    auto result = check(commands.download(bins));
    check(check(device.submit(std::move(commands))).wait());
    auto values = check(result.wait());
    for (unsigned i = 0; i < 7; ++i) require(values[i] == (100003u + 6u - i) / 7u, "CPU atomic increment lost updates");
}

void aliased_resources(Device &device) {
    Kernel1D kernel = [](BufferRead<std::uint32_t>, BufferReadWrite<std::uint32_t> input,
                         BufferWrite<std::uint32_t> output) {
        set_block_size(32);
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
            check(commands.dispatch(pipeline(buffer, input, buffer), count));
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
        set_block_size(32);
        const auto id = dispatch_id().x;
        out.write(id, id);
        for_(4u, [&](UInt i) { out.write(id, input->read(id) + increment->value() + i); });
    };
    CompilationDiagnostics jit;
    auto pipeline = check(device.compile(kernel, {.diagnostics = &jit}));
    require(jit.cpu_program_cache_hit == false, "first CPU compile reused an unrelated program");
    const auto bytes = jit.artifact_bytes;
    pipeline = check(device.compile(kernel, {.diagnostics = &jit}));
    require(bytes.value_or(0) && bytes == jit.artifact_bytes, "CPU JIT hit lost its artifact size");
    require(jit.cpu_program_cache_hit == true && !jit.llvm_lowering_ms && !jit.native_codegen_and_link_ms,
            "repeat CPU compile did not reuse native code");
    require((pipeline.generated_source().find("runes_cpu_specialized_") != std::string::npos) == (count <= 16384),
            "read-only buffer capture did not respect the bounded specialization budget");
    auto run = [&](const Buffer<std::uint32_t> &out, bool aliased, unsigned value, unsigned scale) {
        CommandEncoder commands;
        check(commands.dispatch(pipeline(out), count));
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
    pipeline = check(device.compile(kernel, {.diagnostics = &jit}));
    require(jit.cpu_program_cache_hit == (count > 16384),
            "CPU JIT cache did not distinguish a changed snapshot from a dynamic input");
    run(output, false, 9u, 5u);
    run(input, true, 9u, 5u);
    check(input.upload(std::vector<std::uint32_t>(count, 9u)));
    run(output, false, 9u, 5u);
    auto oversized = device.create_buffer<std::uint32_t>(count + 1u);
    CommandEncoder invalid;
    check(invalid.dispatch(pipeline(oversized), count + 1u));
    const auto failed = check(device.submit(std::move(invalid))).wait();
    require(!failed && failed.error().code == ErrorCode::out_of_bounds,
            "CPU frozen capture omitted its dynamic index bounds check");
}

void detached_captures(Device &device) {
    auto table = [](const Buffer<unsigned> &input) {
        BindingTable bindings;
        bindings.add(input);
        return bindings;
    };
    std::weak_ptr<rhi::BufferState> original;
    const auto detached = [&] {
        const auto input = check(device.create_buffer<unsigned>(std::array{7u, 0u}));
        original = input.state();
        Kernel1D kernel = [input](BufferWrite<unsigned> out, UInt value) {
            out.write(0u, value);
            out.write(1u, input->read(0u));
        };
        auto specialized = check(device.compile(kernel));
        auto dynamic = check(device.compile(kernel, {.immutable_fact_bytes = 0}));
        constexpr auto symbol = "runes_cpu_specialized_";
        require(specialized.generated_source().find(symbol) != std::string::npos &&
                    dynamic.generated_source().find(symbol) == std::string::npos,
                "CPU ignored the capture specialization budget");
        return UnboundShader{table(input), std::move(specialized)};
    }();
    require(original.expired(), "CPU frozen snapshot retained the original buffer");

    auto equal = check(device.create_buffer<unsigned>(std::array{7u, 0u}));
    auto changed = check(device.create_buffer<unsigned>(std::array{11u, 0u}));
    auto out = device.create_buffer<unsigned>(2);
    CommandEncoder commands;
    check(commands.dispatch(detached.bind(table(equal))(equal, 13u), 1u));
    check(commands.dispatch(detached.bind(table(changed))(out, 19u), 1u));
    check(check(device.submit(std::move(commands))).wait());
    require(check(equal.download_at(1)) == 13u && check(out.download_at(1)) == 11u,
            "CPU used a frozen snapshot across an aliased writer or a different binding");
}

template <unsigned words> void independent_arrays(Device &device) {
    Kernel1D kernel = [](BufferWrite<uint2> output) {
        Array<std::uint32_t, words> scratch;
        const auto id = dispatch_id().x, index = id % words;
        const auto initial = scratch.read(index);
        scratch.write(index, id + 17u);
        output.write(id, make_uint2(initial, scratch.read(index)));
    };
    auto out = device.create_buffer<uint2>(137);
    for (const unsigned group : {1u, 32u, 64u}) {
        const auto pipeline = check(device.compile(kernel.with_block_size(ThreadgroupSize::one(group))));
        CommandEncoder commands;
        check(commands.dispatch(pipeline(out), 137u));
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
    auto run = [&](float increment, bool fast_math = false, bool expect_cached = false, unsigned width = 0) {
        auto device = check(runes::tests::create_cpu_device(
            {.worker_threads = 2, .cache_directory = directory, .statistics = statistics}, width));
        Kernel1D kernel = [increment](BufferWrite<float> out) { out.write(0u, increment); };
        CompilationDiagnostics diagnostics;
        auto pipeline = check(device.compile(kernel, {.fast_math = fast_math, .diagnostics = &diagnostics}));
        if (increment == 3.f)
            require(diagnostics.optimized_ir_cache_hit == expect_cached && diagnostics.optimized_ir_cache_lookup_ms &&
                        !diagnostics.codegen_cache_hit && !diagnostics.codegen_cache_lookup_ms,
                    "CPU optimization cache did not survive device recreation or recover from corruption");
        require(diagnostics.cpu_object_cache_hit == expect_cached &&
                    diagnostics.llvm_lowering_ms.has_value() != expect_cached &&
                    diagnostics.cpu_object_cache_lookup_ms && diagnostics.native_codegen_and_link_ms &&
                    diagnostics.llvm_optimization_ms.has_value() != expect_cached,
                "CPU cache diagnostics do not describe the current compile request");
        require(diagnostics.cpu_selected_vector_width == diagnostics.cpu_effective_vector_width &&
                    (!width || diagnostics.cpu_effective_vector_width == width),
                "cached compilation reported the wrong CPU vector width");
        auto repeat = check(device.compile(kernel, {.fast_math = fast_math, .diagnostics = &diagnostics}));
        require(diagnostics.cpu_program_cache_hit == true && !diagnostics.cpu_object_cache_hit &&
                    !diagnostics.cpu_object_cache_lookup_ms && !diagnostics.native_codegen_and_link_ms &&
                    repeat.generated_source() == pipeline.generated_source(),
                "CPU program reuse should bypass disk lookup and native compilation");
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
    // The same IR in one cache directory must never reuse another packet ABI.
    for (unsigned width : {4u, 8u, 16u}) run(5.0f, false, false, width);
    for (unsigned width : {4u, 8u, 16u}) run(5.0f, false, true, width);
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
        CompilationDiagnostics diagnostics;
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

    // Cache hits must restore persistent locals, private/shared storage, barrier
    // continuation state and both ordinary and guarded-specialized entry points.
    for (const bool cached : {false, true}) {
        auto device = check(cpu::create_device({.worker_threads = 2, .cache_directory = directory}));
        auto input = check(device.create_buffer<std::uint32_t>(std::array{7u}));
        Kernel1D kernel = [input](BufferWrite<std::uint32_t> output) {
            const auto lane = thread_id().x;
            Array<std::uint32_t, 3> scratch;
            set_block_size(4);
            ThreadgroupArray<std::uint32_t, 4> shared;
            scratch.write(lane % 3u, lane + 10u);
            Var<std::uint32_t> sum{0u};
            for_(2u, [&](UInt round) {
                shared.write(lane, lane + round);
                threadgroup_barrier();
                sum.store(sum.load() + shared.read((lane + 1u) % 4u));
                threadgroup_barrier();
            });
            output.write(lane, scratch.read(lane % 3u) + sum.load() + input->read(0u));
        };
        CompilationDiagnostics diagnostics;
        auto pipeline = check(device.compile(kernel, {.optimize_ir = false, .diagnostics = &diagnostics}));
        require(diagnostics.cpu_object_cache_hit == cached && diagnostics.llvm_lowering_ms.has_value() != cached &&
                    diagnostics.cpu_effective_vector_width == 1u,
                "cached cooperative kernel did not bypass lowering or restore scalar execution");
        auto output = device.create_buffer<std::uint32_t>(4);
        for (const auto value : {7u, 9u}) {
            check(input.upload(std::array{value}));
            CommandEncoder commands;
            check(commands.dispatch(pipeline(output), 4u));
            check(check(device.submit(std::move(commands))).wait());
            const auto result = check(output.download());
            for (unsigned i = 0; i < 4; ++i)
                require(result[i] == i + 2u * ((i + 1u) % 4u) + 11u + value,
                        "cached cooperative layout or mutable-capture fallback changed execution");
        }
    }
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
        CompilationDiagnostics diagnostics;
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
    const auto arithmetic_ir = runes::tests::executable(arithmetic), flat_ir = runes::tests::executable(flat),
               nested_ir = runes::tests::executable(nested);
    for (const auto *function : {&arithmetic_ir, &flat_ir, &nested_ir}) {
        runes::tests::artifact_snapshot("ir", std::to_string(ir::stable_hash(*function)) + "\n" + ir::dump(*function));
        for (const bool fast_math : {false, true})
            (void)check(cpu::detail::compile(*function, {.fast_math = fast_math}, {}));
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

void masked_textures(Device &device) {
    std::vector<float4> pixels;
    for (unsigned i = 0; i < 21; ++i) pixels.push_back(float4{float(i), float(i + 1), float(i + 2), 1.f});
    auto input = device.create_texture2d<float4>(7, 3);
    auto output = device.create_texture2d<float4>(7, 3);
    check(input.upload(std::span{pixels}));
    check(output.upload(std::vector<float4>(21, float4{})));
    auto sampler = device.create_sampler();
    Kernel2D kernel = [](TextureRead<float4> input, SamplerRef sampler, TextureWrite<float4> output) {
        set_block_size(4, 2);
        const auto d = dispatch_id();
        const auto id = d.y * 7u + d.x;
        const auto skip = (id % 4u) == 0u;
        Var<float2> uv = float2{std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::quiet_NaN()};
        if_(skip, [] { return_(); });
        uv.store(make_float2((cast<float>(d.x) + .5f) / 7.f, (cast<float>(d.y) + .5f) / 3.f));
        const auto xy = make_uint2(d.x, d.y);
        const auto sample = input.sample_level(sampler, uv.load(), 0.f);
        output.write(xy, input.read(xy) + sample);
    };
    auto pipeline = check(device.compile(kernel));
    CommandEncoder commands;
    check(commands.dispatch(pipeline(input, sampler, output), DispatchSize{7, 3, 1}));
    check(check(device.submit(std::move(commands))).wait());
    const auto actual = check(output.download());
    for (unsigned i = 0; i < pixels.size(); ++i)
        for (unsigned component = 0; component < 4; ++component)
            require(actual[i][component] == (i % 4u ? pixels[i][component] * 2.f : 0.f),
                    "masked texture read/write/sample changed values or sampled an inactive invalid coordinate");
}

void divergent_masks(Device &device) {
    constexpr unsigned count = 67;
    auto output = device.create_buffer<std::uint32_t>(count);
    check(output.upload(std::vector<std::uint32_t>(count, 0xdeadbeefu)));
    auto input = check(device.create_buffer<std::uint32_t>(std::vector<std::uint32_t>(count, 5u)));
    Kernel1D kernel = [](BufferRead<std::uint32_t> input, BufferWrite<std::uint32_t> output) {
        const auto id = dispatch_id().x;
        Var<std::uint32_t> address = UINT32_MAX;
        if_((id % 4u) == 0u, [] { return_(); });
        address.store(id);
        // Inactive lanes have an invalid address and a zero divisor.
        Var<std::uint32_t> sum = input.read(address.load()) + 12u / (id % 4u);
        const auto quotient = cast<std::uint32_t>(cast<float>(id) / cast<float>(id % 4u));
        if_(quotient < input.size(), [&] { sum.store(sum.load() + input.read(quotient)); });
        for_(id % 7u + 1u, [&](UInt i) {
            if_(i == 1u, [] { continue_(); });
            for_(6u, [&](UInt j) {
                if_(j == id % 3u + 2u, [] { break_(); });
                if_(j == 1u, [] { continue_(); });
                sum.store(sum.load() + i * 10u + j);
            });
            if_((i == 2u) & ((id % 4u) == 2u), [&] {
                output.write(id, sum.load());
                return_();
            });
        });
        output.write(id, sum.load() + 1000u);
    };
    for (const unsigned group : {1u, 3u, 8u, 31u}) {
        auto pipeline = check(device.compile(kernel.with_block_size(ThreadgroupSize::one(group))));
        check(output.upload(std::vector<std::uint32_t>(count, 0xdeadbeefu)));
        CommandEncoder commands;
        check(commands.dispatch(pipeline(input, output), count));
        check(check(device.submit(std::move(commands))).wait());
        const auto actual = check(output.download());
        for (unsigned id = 0; id < count; ++id) {
            unsigned expected = 0xdeadbeefu;
            if (id % 4u) {
                unsigned sum = 10u + 12u / (id % 4u);
                bool returned = false;
                for (unsigned i = 0; i < id % 7u + 1u; ++i) {
                    if (i == 1u) continue;
                    for (unsigned j = 0; j < 6u; ++j) {
                        if (j == id % 3u + 2u) break;
                        if (j == 1u) continue;
                        sum += i * 10u + j;
                    }
                    if (i == 2u && id % 4u == 2u) {
                        returned = true;
                        break;
                    }
                }
                expected = sum + (returned ? 0u : 1000u);
            }
            require(actual[id] == expected, "divergent masks revived an exited lane or corrupted nested loops");
        }
    }
}

void strict_libm(Device &device) {
    std::vector<float> values{0.f,
                              -0.f,
                              std::numeric_limits<float>::denorm_min(),
                              -std::numeric_limits<float>::denorm_min(),
                              8192.f,
                              -8192.f,
                              1e30f,
                              -1e30f,
                              INFINITY,
                              -INFINITY,
                              NAN};
    for (int i = -2048; i <= 2048; ++i) values.push_back(i * .125f);
    const auto run = [&](bool sparse) {
        auto input = check(device.create_buffer<float>(values));
        constexpr unsigned operations = 8;
        auto output = check(device.create_buffer<float>(std::vector<float>(values.size() * operations, 123.f)));
        Kernel1D kernel = [operations, sparse](BufferRead<float> input, BufferWrite<float> output) {
            set_block_size(31);
            const auto id = dispatch_id().x;
            if (sparse) if_((id % 5u) == 4u, [] { return_(); });
            const auto value = input.read(id);
            output.write(id * operations, sin(value));
            output.write(id * operations + 1u, cos(value));
            output.write(id * operations + 2u, acos(value));
            output.write(id * operations + 3u, atan2(value, Float{-.75f}));
            output.write(id * operations + 4u, exp(value));
            output.write(id * operations + 5u, exp2(value));
            output.write(id * operations + 6u, log2(value));
            output.write(id * operations + 7u, pow(value, Float{1.25f}));
        };
        auto pipeline = check(device.compile(kernel, {.fast_math = false}));
        CommandEncoder commands;
        check(commands.dispatch(pipeline(input, output), static_cast<unsigned>(values.size())));
        check(check(device.submit(std::move(commands))).wait());
        const auto actual = check(output.download());
        for (unsigned i = 0; i < values.size(); ++i) {
            const float x = values[i];
            const float reference[]{std::sin(x), std::cos(x),  std::acos(x), std::atan2(x, -.75f),
                                    std::exp(x), std::exp2(x), std::log2(x), std::pow(x, 1.25f)};
            for (unsigned op = 0; op < operations; ++op) {
                const float expected = sparse && i % 5u == 4u ? 123.f : reference[op];
                const auto value = actual[i * operations + op];
                require(std::isnan(expected) ? std::isnan(value)
                                             : std::bit_cast<unsigned>(value) == std::bit_cast<unsigned>(expected),
                        "SIMD math differs from strict libm or changed an inactive lane");
            }
        }
    };
    run(false);
    run(true);
}

int main(int argc, char **argv) {
    try {
        const unsigned width = argc == 2 ? std::stoul(argv[1]) : 0;
        snapshot_lowering();
        auto reference = interpreter::create_device();
        auto cpu = check(runes::tests::create_cpu_device({.worker_threads = 4}, width));
        CompilationDiagnostics width_diagnostics;
        Kernel1D width_kernel = [](BufferWrite<float> out) { out.write(dispatch_id().x, 1.f); };
        check(cpu.compile(width_kernel, {.diagnostics = &width_diagnostics}));
        require(width_diagnostics.cpu_selected_vector_width.has_value() &&
                    width_diagnostics.cpu_selected_vector_width == width_diagnostics.cpu_effective_vector_width &&
                    (!width || *width_diagnostics.cpu_effective_vector_width == width),
                "CPU packet width diagnostics disagree with request");
        Kernel1D cooperative = [](BufferWrite<float> out) {
            threadgroup_barrier();
            out.write(dispatch_id().x, 1.f);
        };
        check(cpu.compile(cooperative, {.diagnostics = &width_diagnostics}));
        require(width_diagnostics.cpu_effective_vector_width == 1 &&
                    (!width || width_diagnostics.cpu_selected_vector_width == width),
                "CPU scalar fallback must retain selected width diagnostics");
        divergent_masks(cpu);
        masked_textures(cpu);
        auto expected = arithmetic(reference), actual = arithmetic(cpu);
        for (std::size_t i = 0; i < actual.size(); ++i)
            require(std::abs(actual[i] - expected[i]) < 2e-5f, "LLVM arithmetic differs from Interpreter");
        require(barriers(cpu) == barriers(reference), "CPU barrier/private/shared state differs from Interpreter");
        atomics(cpu);
        aliased_resources(cpu);
        captured_resources(cpu, 65);
        captured_resources(cpu, 20000);
        detached_captures(cpu);
        independent_arrays<13>(cpu);
        independent_arrays<2049>(cpu);
        compilation_cache();
        numeric_casts<std::uint32_t>(cpu, {-.75f, 0.f, 1.75f, 4294967040.f}, {0u, 0u, 1u, 0xffffff00u});
        numeric_casts<std::int32_t>(cpu, {-2147483648.f, -1.75f, 0.f, 2147483520.f},
                                    {std::numeric_limits<std::int32_t>::min(), -1, 0, 2147483520});
        numeric_division(cpu);
        strict_math(cpu);
        strict_libm(cpu);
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
