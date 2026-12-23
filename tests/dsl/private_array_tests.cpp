#include "../common/recording.hpp"
#include "../common/backend_device.hpp"
#ifdef RUNES_TEST_MSL
#include <runes/codegen/msl.hpp>
#endif
#include <array>
#include <bit>
#include <limits>
#include <optional>
#include <stdexcept>
#include <iostream>

using namespace runes;
namespace {
void check(bool condition, const char *message) {
    if (!condition) throw std::runtime_error(message);
}
template <typename T> T require(std::expected<T, Error> value) {
    if (!value) throw std::runtime_error(value.error().describe());
    return std::move(*value);
}
void require(std::expected<void, Error> value) {
    if (!value) throw std::runtime_error(value.error().describe());
}
template <typename Index>
concept PrivateIndex = requires(const PrivateArray<float> &a, Index index) { a.read(index); };
static_assert(PrivateIndex<UInt> && PrivateIndex<unsigned> && !PrivateIndex<Float> && !PrivateIndex<bool>);

void contracts() {
    for (const auto count : {std::size_t{0}, std::size_t{std::numeric_limits<std::uint32_t>::max()} + 1u}) {
        Kernel1D invalid = [&] { PrivateArray<float> values(count); };
        check(invalid.build_error().has_value(), "invalid private array extent was accepted");
        check(invalid.build_error()->message.find("private array count") != std::string::npos,
              "invalid private array extent lost its diagnostic");
    }
    std::optional<PrivateArray<float>> escaped;
    Kernel1D first = [&] { escaped.emplace(7u); };
    Kernel1D second = [&] { (void)escaped->read(0u); };
    check(!first.build_error() && second.build_error(), "private array crossed recording contexts");
    bool expired = false;
    try {
        escaped->write(0u, 1.f);
    } catch (const dsl::detail::BuildFailure &) {
        expired = true;
    }
    check(expired, "private array survived its recording lifetime");
    Kernel1D fixed = [](BufferWrite<float> out) {
        Array<float, 7> a;
        a.write(0u, 3.f);
        out.write(0u, a.read(0u));
    };
    Kernel1D selected = [](BufferWrite<float> out) {
        PrivateArray<float> a(7u);
        a.write(0u, 3.f);
        out.write(0u, a.read(0u));
    };
    check(!fixed.build_error() && !selected.build_error(), "private array recording failed");
    check(ir::stable_hash(runes::tests::executable(fixed)) == ir::stable_hash(runes::tests::executable(selected)),
          "host extent changed static array IR");
#ifdef RUNES_TEST_MSL
    const auto msl = require(codegen::compile_msl(runes::tests::executable(selected)));
    check(msl.source.find("thread float private0[7];") != std::string::npos &&
              msl.source.find("#pragma clang loop unroll(disable)") != std::string::npos &&
              msl.source.find("private0[runes_private_init0] = float{};") != std::string::npos,
          "MSL private storage lost its exact extent or explicit zero initialization");
    check(msl.source.find("volatile ") == std::string::npos, "constant private index gained a materialization barrier");
    Kernel1D dynamic = [](BufferWrite<float> out) {
        PrivateArray<float> values(4u);
        out.write(dispatch_id().x, values.read(dispatch_id().x % 4u));
    };
    for (const auto fast_math : {false, true}) {
        const auto dynamic_msl =
            require(codegen::compile_msl(runes::tests::executable(dynamic), {.fast_math = fast_math}));
        check(dynamic_msl.source.find("volatile float runes_expr") != std::string::npos,
              "dynamic private float read lost its materialization boundary");
    }
    Kernel1D other_types = [](BufferWrite<float3> out) {
        PrivateArray<float3> vectors(4u);
        PrivateArray<std::uint32_t> integers(4u);
        const auto index = dispatch_id().x % 4u;
        out.write(integers.read(index), vectors.read(index));
    };
    check(require(codegen::compile_msl(runes::tests::executable(other_types))).source.find("volatile ") ==
              std::string::npos,
          "private float workaround changed integer or aggregate reads");
#endif
}

void floating_snapshots(Device &device) {
    const std::array<std::uint32_t, 10> words{0u,          0x80000000u, 1u,          0x80000001u, 0x7f800000u,
                                              0xff800000u, 0x7fc12345u, 0xffc23456u, 0x3f333333u, 0xbecccccdu};
    std::array<float, words.size()> values{};
    for (unsigned i = 0; i < words.size(); ++i) values[i] = std::bit_cast<float>(words[i]);
    auto input = require(device.create_buffer<float>(values));
    Kernel1D kernel = [](BufferRead<float> input, BufferWrite<uint2> output) {
        PrivateArray<float> storage(10u);
        for_(10u, [&](UInt i) { storage.write(i, input.read(i)); });
        const auto index = dispatch_id().x % 10u;
        const auto saved = storage.read(index);
        storage.write(index, input.read((index + 1u) % 10u));
        output.write(dispatch_id().x,
                     make_uint2(bitcast<std::uint32_t>(saved), bitcast<std::uint32_t>(storage.read(index))));
    };
    for (const auto optimize : {false, true}) {
        auto output = device.create_buffer<uint2>(30u);
        auto shader = require(device.compile(kernel, {.optimize_ir = optimize}));
        CommandEncoder commands;
        require(commands.dispatch(shader(input, output), 30u));
        require(require(device.submit(std::move(commands))).wait());
        const auto actual = require(output.download());
        for (unsigned i = 0; i < actual.size(); ++i)
            check(actual[i] == uint2{words[i % 10u], words[(i + 1u) % 10u]},
                  "private float snapshot changed signed zero, subnormal, infinity, NaN payload or overwrite order");
    }
}

void execution(Device &device) {
    for (const unsigned count : {1u, 2u, 7u, 64u, 128u}) {
        Kernel1D kernel = [count](BufferWrite<std::uint32_t> out) {
            PrivateArray<std::uint32_t> values(count);
            const auto lane = dispatch_id().x;
            const auto index = lane % count;
            const auto initial = values.read(index);
            for_(values.size(), [&](UInt i) { values.write(i, lane * 1000u + i); });
            // Dynamic index, branch, snapshot and overwrite all share one array.
            const auto saved = values.read(index);
            if_(index < count, [&] { values.write(index, values.read(index) + 100u); });
            out.write(lane * 3u, initial);
            out.write(lane * 3u + 1u, saved);
            out.write(lane * 3u + 2u, values.read(index));
        };
        check(!kernel.build_error(), "selected extent kernel recording failed");
        check(runes::tests::executable(kernel).private_allocations.size() == 1u &&
                  runes::tests::executable(kernel).private_allocations.front().count == count,
              "private array did not retain the exact host extent");
        for (const auto optimize : {false, true}) {
            auto output = device.create_buffer<std::uint32_t>(51u);
            auto shader = require(device.compile(kernel, {.optimize_ir = optimize}));
            CommandEncoder commands;
            require(commands.dispatch(shader(output), 17u));
            require(require(device.submit(std::move(commands))).wait());
            const auto actual = require(output.download());
            for (unsigned lane = 0; lane < 17u; ++lane) {
                const auto expected = lane * 1000u + lane % count;
                if (actual[lane * 3u] != 0u || actual[lane * 3u + 1u] != expected ||
                    actual[lane * 3u + 2u] != expected + 100u) {
                    std::cerr << "extent=" << count << " optimize=" << optimize << " lane=" << lane
                              << " actual=" << actual[lane * 3u] << ',' << actual[lane * 3u + 1u] << ','
                              << actual[lane * 3u + 2u] << " expected=0," << expected << ',' << expected + 100u << '\n';
                    throw std::runtime_error(
                        "private array zero initialization, indexing, lane isolation or read snapshot changed");
                }
            }
        }
    }
}

void aggregate_initialization(Device &device) {
    Kernel1D kernel = [](BufferWrite<float4> output) {
        PrivateArray<float3> vectors(3u);
        PrivateArray<bool> flags(3u);
        PrivateArray<float2x2> matrices(3u);
        const auto index = dispatch_id().x % 3u;
        const auto vector = vectors.read(index);
        const auto matrix = matrices.read(index);
        for_(2u, [&](UInt) {
            output.write(dispatch_id().x,
                         make_float4(extract<0>(vector), extract<2>(vectors.read(index)),
                                     cast<float>(flags.read(index)),
                                     extract<1>(extract<1>(matrix)) + extract<0>(extract<0>(matrices.read(index)))));
        });
    };
    for (const auto optimize : {false, true}) {
        auto output = device.create_buffer<float4>(7u);
        auto shader = require(device.compile(kernel, {.optimize_ir = optimize}));
        CommandEncoder commands;
        require(commands.dispatch(shader(output), 7u));
        require(require(device.submit(std::move(commands))).wait());
        for (const auto &value : require(output.download()))
            check(value == float4{}, "private vector, boolean or matrix initialization changed");
    }
}
// A fixed cache with an uncached overflow tail is reused by successive
// iterations. Its incoming state and its final checksum cross a loop boundary.
void loop_carried_storage(Device &device) {
    Kernel1D kernel = [](BufferWrite<std::uint32_t> output, Uniform<std::uint32_t> bias) {
        PrivateArray<uint4> a(64u), b(64u), c(64u);
        const auto lane = dispatch_id().x;
        Var<std::uint32_t> checksum = extract<0>(a.read(lane % 64u));
        for_(2u, [&](UInt epoch) {
            for_(96u, [&](UInt row) {
                const auto value = lane * 257u + epoch * 65537u + row + 1u + bias.value();
                if_(row < 64u, [&] {
                    a.write(row, make_uint4(value, value + 1u, value + 2u, value + 3u));
                    b.write(row, make_uint4(value + 4u, value * 2u, value + 5u, value + 6u));
                    c.write(row, make_uint4(value + 7u, value + 8u, value * 3u, value + 9u));
                });
            });
            for_(96u, [&](UInt row) {
                Var<std::uint32_t> value = (lane * 257u + epoch * 65537u + row + 1u + bias.value()) * 6u;
                if_(row < 64u,
                    [&] { value.store(extract<0>(a.read(row)) + extract<1>(b.read(row)) + extract<2>(c.read(row))); });
                checksum.store(checksum.load() + value.load());
            });
            checksum.store(checksum.load() + output.size());
            output.write(lane * 3u + epoch, checksum.load());
        });
        output.write(lane * 3u + 2u, checksum.load());
    };
    check(!kernel.build_error(), "loop-carried private storage did not record");
    const auto &function = runes::tests::executable(kernel);
    check(function.private_allocations.size() == 3u, "loop boundary changed logical allocations");
    for (const auto &allocation : function.private_allocations)
        check(allocation.count == 64u, "loop boundary changed logical capacity");
#ifdef RUNES_TEST_MSL
    const auto msl = require(codegen::compile_msl(function));
    check(msl.source.find("__attribute__((noinline)) void runes_loop_") != std::string::npos,
          "MSL lost the private loop entry boundary");
#endif
    for (const bool optimize : {false, true}) {
        auto output = device.create_buffer<std::uint32_t>(51u);
        auto pipeline = require(device.compile(kernel, {.optimize_ir = optimize}));
        auto bias = device.create_uniform(7u);
        for (const unsigned offset : {7u, 11u}) {
            CommandEncoder commands;
            require(commands.update(bias, offset));
            require(commands.dispatch(pipeline(output, bias), 17u));
            require(require(device.submit(std::move(commands))).wait());
            const auto values = require(output.download());
            for (unsigned lane = 0; lane < 17u; ++lane) {
                std::uint32_t expected = 0u;
                for (unsigned epoch = 0; epoch < 2u; ++epoch) {
                    for (unsigned row = 0; row < 96u; ++row)
                        expected += (lane * 257u + epoch * 65537u + row + 1u + offset) * 6u;
                    expected += 51u;
                    check(values[lane * 3u + epoch] == expected, "loop boundary changed cached/overflow values");
                }
                check(values[lane * 3u + 2u] == expected, "loop boundary discarded a final store");
            }
        }
    }
}

void private_intervals(Device &device) {
    // Cached rays store the ID, origin and interval in separate private arrays.
    // Successive loops use the exit distance and then the whole interval.
    Kernel1D kernel = [](BufferWrite<float4> output) {
        PrivateArray<unsigned> ids(2u);
        PrivateArray<float3> origins(2u);
        PrivateArray<float> enter(2u), exit(2u);
        const auto lane = dispatch_id().x;
        const auto slot = lane % 2u;
        const auto t = cast<float>(lane) + 2.f;
        ids.write(slot, lane);
        origins.write(slot, make_float3(t, t, t));
        enter.write(slot, t - 1.f);
        exit.write(slot, t + 1.f);
        Var<float> upper = 0.f, value = 0.f;
        for_(slot + 1u, [&](UInt i) { upper = max(upper.load(), exit.read(i)); });
        for_(slot + 1u, [&](UInt i) {
            const auto p = origins.read(i);
            const auto a = enter.read(i), b = exit.read(i);
            if_(all(p.x >= a, p.x < b), [&] { value = cast<float>(ids.read(i)) + 1.f; });
        });
        output.write(lane, make_float4(upper.load(), value.load(), enter.read(slot), exit.read(slot)));
    };
#ifdef RUNES_TEST_MSL
    const auto msl = require(codegen::compile_msl(runes::tests::executable(kernel)));
    check(msl.source.find("runes_loop_") == std::string::npos, "dynamic float reads escaped the owning function");
    Kernel1D self_contained = [](BufferWrite<float> out) {
        PrivateArray<float> values(2u);
        for_(2u, [&](UInt i) {
            values.write(i, cast<float>(i));
            out.write(i, values.read(i));
        });
    };
    const auto local = require(codegen::compile_msl(runes::tests::executable(self_contained)));
    check(local.source.find("runes_loop_") != std::string::npos, "self-contained loop lost its MSL helper");
#endif
    for (bool optimize : {false, true}) {
        auto output = device.create_buffer<float4>(17);
        auto pipeline = require(device.compile(kernel, {.optimize_ir = optimize}));
        CommandEncoder commands;
        require(commands.dispatch(pipeline(output), 17u));
        require(require(device.submit(std::move(commands))).wait());
        const auto values = require(output.download());
        for (unsigned lane = 0; lane < values.size(); ++lane) {
            const auto x = static_cast<float>(lane) + 1.f;
            check(values[lane] == float4{x + 2.f, x, x, x + 2.f}, "private interval was lost across loops");
        }
    }
}

void unused_private_storage(Device &device) {
    Kernel1D empty = [] { PrivateArray<uint4> unused(64u); };
    const auto unoptimized = require(ir::prepare_function(runes::tests::executable_ptr(empty), {.enabled = false}));
    const auto optimized = require(ir::prepare_function(runes::tests::executable_ptr(empty)));
    check(unoptimized.function->private_allocations.size() == 1u && optimized.function->private_allocations.empty(),
          "unreferenced private storage survived preparation or changed recording");
    Kernel1D kernel = [](BufferWrite<uint4> output, Uniform<unsigned> enabled) {
        PrivateArray<uint4> dead_head(64u);
        PrivateArray<uint4> values(3u);
        PrivateArray<float2x2> dead_matrix(2u);
        PrivateArray<unsigned> write_only(1u);
        PrivateArray<bool> dead_tail(7u);
        const auto lane = dispatch_id().x;
        const auto index = lane % 3u;
        values.write(index, make_uint4(lane, lane + 17u, lane * 3u, 0x80000000u ^ lane));
        // Even without a read, this write can report a bounds error. Its
        // allocation must survive; only the truly unused declarations go.
        if_(enabled.value() != 0u, [&] { write_only.write(lane, lane); });
        output.write(lane, values.read(index));
    };
    const auto kept = require(ir::prepare_function(runes::tests::executable_ptr(kernel)));
    check(kept.function->private_allocations.size() == 2u && kept.function->private_allocations[0].count == 3u &&
              kept.function->private_allocations[1].count == 1u,
          "private remapping lost a live extent or write-only storage");
    for (const bool optimize : {false, true}) {
        auto output = device.create_buffer<uint4>(17u);
        auto enabled = device.create_uniform(0u);
        auto pipeline = require(device.compile(kernel, {.optimize_ir = optimize}));
        CommandEncoder commands;
        require(commands.dispatch(pipeline(output, enabled), 17u));
        require(require(device.submit(std::move(commands))).wait());
        const auto actual = require(output.download());
        for (unsigned lane = 0; lane < actual.size(); ++lane)
            check(actual[lane] == uint4{lane, lane + 17u, lane * 3u, 0x80000000u ^ lane},
                  "private allocation compaction changed lane isolation or indexed values");
        if (device.implementation()->kind() == rhi::BackendKind::interpreter) {
            CommandEncoder invalid;
            require(invalid.update(enabled, 1u));
            require(invalid.dispatch(pipeline(output, enabled), 17u));
            auto submission = device.submit(std::move(invalid));
            check(!submission || !submission->wait(),
                  "discarding private declarations suppressed a write-only bounds error");
        }
    }
}

} // namespace
int main(int argc, char **argv) {
    try {
        contracts();
        auto device = tests::create_device(argc > 1 ? argv[1] : "");
        if (!device) {
            std::cerr << device.error().describe() << '\n';
            return device.error().code == ErrorCode::backend_unavailable ? 77 : 1;
        }
        execution(*device);
        floating_snapshots(*device);
        aggregate_initialization(*device);
        loop_carried_storage(*device);
        private_intervals(*device);
        unused_private_storage(*device);
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
