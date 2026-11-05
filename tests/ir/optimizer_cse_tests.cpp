#include "../common/recording.hpp"
#include <runes/runtime/diagnostics.hpp>
#include "../common/backend_device.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <iostream>
#include <limits>
#include <stdexcept>

using namespace runes;
namespace {
void check(bool value, const char *message) {
    if (!value) throw std::runtime_error{message};
}
template <class T> T require(std::expected<T, Error> value) {
    if (!value) throw std::runtime_error{value.error().describe()};
    return std::move(*value);
}
void require(std::expected<void, Error> value) {
    if (!value) throw std::runtime_error{value.error().describe()};
}
void run(const Device &device, BoundKernel kernel, unsigned count) {
    CommandEncoder commands;
    require(commands.dispatch(std::move(kernel), count));
    require(require(device.submit(std::move(commands))).wait());
}
void strict_snapshots(const Device &device) {
    const std::array<float, 8> values{0.f,
                                      -0.f,
                                      1.25f,
                                      -3.5f,
                                      1e-30f,
                                      1e20f,
                                      std::numeric_limits<float>::infinity(),
                                      std::bit_cast<float>(0x7fc12345u)};
    const auto input = require(device.create_buffer<float>(values));
    const auto output = device.create_buffer<uint4>(values.size());
    Kernel1D kernel = [](BufferRead<float> in, BufferWrite<uint4> out) {
        const auto id = dispatch_id().x;
        const auto x = in.read(id);
        Var<float> state = x;
        const auto snapshot = state.load();
        const auto first = snapshot * 1.25f + 0.125f;
        Var<float> branch = 0.f;
        if_else((id & 1u) != 0u, [&] { branch.store(snapshot * 1.25f + 0.125f); },
                [&] { branch.store(snapshot * 1.25f + 0.125f); });
        state.store(x + 2.f);
        const auto repeated = snapshot * 1.25f + 0.125f;
        const auto changed = state.load() * 1.25f + 0.125f;
        out.write(id, make_uint4(bitcast<unsigned>(first), bitcast<unsigned>(branch.load()),
                                 bitcast<unsigned>(repeated), bitcast<unsigned>(changed)));
    };
    std::array<std::vector<uint4>, 2> results;
    CompilationDiagnostics diagnostics;
    for (unsigned mode = 0; mode < 2; ++mode) {
        const auto pipeline = require(
            device.compile(kernel, {.fast_math = false, .optimize_ir = mode != 0u, .diagnostics = &diagnostics}));
        run(device, pipeline(input, output), unsigned(values.size()));
        results[mode] = require(output.download());
    }
    check(diagnostics.preparation.optimizations.expressions_reused > 0, "pure repeated expressions were not reused");
    check(results[0] == results[1], "strict CSE changed floating-point bits across snapshots or branches");
    for (unsigned i = 0; i < values.size(); ++i)
        check(results[1][i][0] == results[1][i][1] && results[1][i][0] == results[1][i][2],
              "a later Var store changed an earlier snapshot");
    check(results[1][2][0] != results[1][2][3], "CSE reused an expression after its mutable operand changed");
}
void immutable_reads(const Device &device) {
    const std::array<unsigned, 4> values{3u, 5u, 7u, 11u};
    const auto input = require(device.create_immutable_buffer<unsigned>(values));
    const auto output = device.create_buffer<uint4>(4);
    Kernel1D kernel = [input](BufferWrite<uint4> out) {
        const auto id = dispatch_id().x;
        const auto a = input->read(id);
        out.write(id, uint4{}); // Another resource's write cannot mutate input.
        Var<unsigned> snapshot = id;
        const auto b = input->read(snapshot.load());
        const auto c = input->read((id + 1u) % 4u);
        out.write(id, make_uint4(a, b, c, 0u));
    };
    std::array<std::vector<uint4>, 2> results;
    CompilationDiagnostics diagnostics;
    for (unsigned mode = 0; mode < 2; ++mode) {
        const auto pipeline = require(device.compile(kernel, {.optimize_ir = mode != 0u, .diagnostics = &diagnostics}));
        if (mode && diagnostics.preparation.optimizations.immutable_reads_reused == 0) {
            std::cerr << runes::dump_diagnostics(diagnostics.preparation) << ir::dump(*pipeline.prepared_ir());
        }
        run(device, pipeline(output), 4u);
        results[mode] = require(output.download());
    }
    check(results[0] == results[1], "immutable read CSE changed output");
    check(diagnostics.preparation.optimizations.immutable_reads_reused > 0,
          "dominated immutable reads were not reused");
    for (unsigned i = 0; i < 4; ++i)
        check(results[1][i] == uint4{values[i], values[i], values[(i + 1u) % 4u], 0u},
              "CSE merged reads with different indices");
    // Interpreter bounds failures are observable. Native buffer bounds are not
    // used as an error oracle; native tests above still exercise valid indices.
    if (device.implementation()->kind() == detail::BackendKind::interpreter) {
        Kernel1D invalid = [input](BufferWrite<uint4> out) {
            const auto index = dispatch_id().x + 4u;
            const auto first = input->read(index);
            const auto second = input->read(index);
            out.write(0u, make_uint4(first, second, 0u, 0u));
        };
        for (bool optimized : {false, true}) {
            const auto pipeline = require(device.compile(invalid, {.optimize_ir = optimized}));
            CommandEncoder commands;
            require(commands.dispatch(pipeline(output), 1u));
            const auto status = require(device.submit(std::move(commands))).wait();
            check(!status && status.error().code == ErrorCode::out_of_bounds,
                  "CSE removed the first observable immutable bounds failure");
        }
    }
}
void mutable_reads(const Device &device) {
    auto data = device.create_buffer<unsigned>(2);
    const auto output = device.create_buffer<uint4>(1);
    Kernel1D kernel = [](BufferReadWrite<unsigned> data, BufferWrite<uint4> out) {
        const auto before = data.read(0u);
        const auto other = data.read(1u);
        data.write(0u, before + 10u);
        const auto after = data.read(0u);
        out.write(0u, make_uint4(before, other, after, data.read(1u)));
    };
    for (bool optimized : {false, true}) {
        require(data.upload(std::array<unsigned, 2>{2u, 9u}));
        const auto pipeline = require(device.compile(kernel, {.optimize_ir = optimized}));
        run(device, pipeline(data, output), 1u);
        check(require(output.download_at(0)) == uint4{2u, 9u, 12u, 9u},
              "mutable read CSE crossed a write or changed the resource index");
    }
}
void ordinary_reads(const Device &device) {
    auto data = require(device.create_buffer<unsigned>(std::array<unsigned, 2>{2u, 9u}));
    const auto output = device.create_buffer<uint4>(2);
    Kernel1D kernel = [](BufferRead<unsigned> data, BufferWrite<uint4> out) {
        const auto id = dispatch_id().x;
        const auto first = data.read(id);
        Var<unsigned> snapshot = id;
        const auto second = data.read(snapshot.load());
        out.write(id, make_uint4(first, second, 0u, 0u));
    };
    CompilationDiagnostics diagnostics;
    for (bool optimized : {false, true}) {
        const auto pipeline = require(device.compile(kernel, {.optimize_ir = optimized, .diagnostics = &diagnostics}));
        run(device, pipeline(data, output), 2u);
        check(require(output.download_at(0)) == uint4{2u, 2u, 0u, 0u} &&
                  require(output.download_at(1)) == uint4{9u, 9u, 0u, 0u},
              "ordinary read CSE changed a saved value");
    }
    check(diagnostics.preparation.optimizations.expressions_reused > 0,
          "ordinary reads in an unchanged memory epoch were not reused");

    // Two binding slots may alias the same mutable allocation. A write through
    // the second slot invalidates the read cache for the first slot too.
    Kernel1D alias = [](BufferRead<unsigned> read, BufferReadWrite<unsigned> write, BufferWrite<uint4> out) {
        const auto before = read.read(0u);
        write.write(0u, before + 10u);
        const auto after = read.read(0u);
        out.write(0u, make_uint4(before, after, read.read(1u), 0u));
    };
    for (bool optimized : {false, true}) {
        require(data.upload(std::array<unsigned, 2>{2u, 9u}));
        const auto pipeline = require(device.compile(alias, {.optimize_ir = optimized}));
        run(device, pipeline(data, data, output), 1u);
        check(require(output.download_at(0)) == uint4{2u, 12u, 9u, 0u},
              "ordinary read CSE crossed a write through an aliasing binding");
    }
}
void protected_runtime_reuse(const Device &device) {
    const std::array values{std::numeric_limits<float>::min(), -std::numeric_limits<float>::min()};
    const auto input = require(device.create_immutable_buffer<float>(values));
    const auto output = device.create_buffer<uint4>(2);
    Kernel1D kernel = [input](BufferWrite<uint4> out) {
        const auto id = dispatch_id().x;
        const auto a = input->read(id);
        const auto first = a * .5f;
        out.write(id, uint4{});
        const auto b = input->read(id);
        const auto repeated = b * .5f;
        out.write(id, make_uint4(bitcast<unsigned>(first * 0x1p100f), bitcast<unsigned>(repeated * 0x1p100f), 0u, 0u));
    };
    std::array<std::vector<uint4>, 2> results;
    CompilationDiagnostics diagnostics;
    for (unsigned mode = 0; mode < 2; ++mode) {
        const auto pipeline = require(device.compile(kernel, {.optimize_ir = mode != 0u, .diagnostics = &diagnostics}));
        run(device, pipeline(output), 2u);
        results[mode] = require(output.download());
        if (mode) {
            for (const auto &node : pipeline.prepared_ir()->nodes)
                if (node.kind == ir::NodeKind::constant && node.type.scalar == runes::ScalarKind::f32)
                    for (unsigned lane = 0; lane < node.type.lanes; ++lane)
                        check((node.immediate[lane] & 0x7fffffffu) != 0x00800000u,
                              "runtime CSE exposed an immutable normal-minimum literal before underflow");
        }
    }
    check(results[0] == results[1], "protected runtime CSE changed native underflow behavior");
    check(diagnostics.preparation.optimizations.immutable_reads_reused > 0 &&
              diagnostics.preparation.optimizations.expressions_reused > 0,
          "floating literal protection unnecessarily disabled runtime read or expression reuse");

    const auto uniform =
        require(device.create_immutable_buffer<float>(std::array<float, 1>{std::numeric_limits<float>::min()}));
    Kernel1D selective = [uniform](BufferWrite<uint4> out) {
        const auto early = uniform->read(0u);
        const auto safe = early * 0x1p100f;
        const auto later = uniform->read(0u);
        out.write(0u, make_uint4(bitcast<unsigned>(safe), bitcast<unsigned>((later * .5f) * 0x1p100f), 0u, 0u));
    };
    for (unsigned mode = 0; mode < 2; ++mode) {
        const auto pipeline =
            require(device.compile(selective, {.optimize_ir = mode != 0u, .diagnostics = &diagnostics}));
        run(device, pipeline(output), 1u);
        results[mode] = require(output.download());
    }
    check(results[0][0] == results[1][0], "protected CSE leaked facts through an earlier unprotected read anchor");
    check(diagnostics.preparation.optimizations.immutable_reads_reused > 0,
          "selective floating protection prevented reuse of an earlier immutable snapshot");
}
void nested_alias_epochs(const Device &device) {
    auto input = require(device.create_buffer<unsigned>(std::array<unsigned, 4>{2u, 3u, 4u, 5u}));
    const auto output = device.create_buffer<uint4>(4);
    Kernel1D kernel = [](BufferRead<unsigned> read, BufferReadWrite<unsigned> write, BufferWrite<uint4> out) {
        const auto id = dispatch_id().x;
        const auto original = read.read(id);
        Var<unsigned> selected = original;
        if_else((id & 1u) == 0u,
                [&] {
                    const auto inherited = read.read(id);
                    if_else(
                        id == 0u,
                        [&] {
                            write.write(id, inherited + 10u);
                            selected.store(read.read(id));
                        },
                        [&] { selected.store(read.read(id)); });
                    selected.store(selected.load() + read.read(id));
                },
                [&] { selected.store(read.read(id) + 100u); });
        out.write(id, make_uint4(original, selected.load(), read.read(id), 0u));
    };
    const std::array expected{uint4{2u, 24u, 12u, 0u}, uint4{3u, 103u, 3u, 0u}, uint4{4u, 8u, 4u, 0u},
                              uint4{5u, 105u, 5u, 0u}};
    for (bool optimized : {false, true}) {
        require(input.upload(std::array<unsigned, 4>{2u, 3u, 4u, 5u}));
        const auto pipeline = require(device.compile(kernel, {.optimize_ir = optimized}));
        run(device, pipeline(input, input, output), 4u);
        const auto actual = require(output.download());
        check(std::equal(expected.begin(), expected.end(), actual.begin()),
              "a nested branch reused an inherited snapshot after an alias write or merge");
    }
}
void conditional_float_facts(const Device &device) {
    const auto tags = require(device.create_immutable_buffer<unsigned>(std::array<unsigned, 2>{0u, 1u}));
    const auto output = device.create_buffer<unsigned>(2);
    for (float excluded : {std::numeric_limits<float>::infinity(), std::bit_cast<float>(0x7fc12345u)}) {
        const auto values = require(
            device.create_immutable_buffer<float>(std::array<float, 2>{std::numeric_limits<float>::min(), excluded}));
        Kernel1D guarded = [tags, values](BufferWrite<unsigned> out) {
            const auto id = dispatch_id().x;
            const auto value = values->read(id);
            if_else(
                tags->read(id) == 0u, [&] { out.write(id, bitcast<unsigned>((value * .5f) * 0x1p100f)); },
                [&] { out.write(id, 0u); });
        };
        std::array<std::vector<unsigned>, 2> results;
        for (unsigned mode = 0; mode < 2; ++mode) {
            const auto pipeline = require(device.compile(guarded, {.optimize_ir = mode != 0u}));
            if (mode)
                for (const auto &node : pipeline.prepared_ir()->nodes)
                    check(node.kind != ir::NodeKind::constant || node.type.scalar != runes::ScalarKind::f32 ||
                              node.immediate[0] != 0x00800000u,
                          "an excluded nonfinite table row hid an unsafe floating literal exposure");
            run(device, pipeline(output), 2u);
            results[mode] = require(output.download());
        }
        check(results[0] == results[1], "path-refined immutable facts changed native underflow behavior");
    }
}
void merged_float_facts(const Device &device) {
    const std::array values{0.f, 1.f, std::numeric_limits<float>::infinity(), std::bit_cast<float>(0x7fc12345u)};
    const auto dynamic = require(device.create_buffer<float>(values));
    const auto merged = device.create_buffer<unsigned>(values.size());
    Kernel1D merge = [](BufferRead<float> input, BufferWrite<unsigned> out) {
        const auto id = dispatch_id().x;
        const auto value = input.read(id);
        Var<float> selected = 0.f;
        if_else(value == 0.f, [&] { selected.store(value); }, [&] { selected.store(value); });
        out.write(id, bitcast<unsigned>(runes::exp(0.f * selected.load())));
    };
    std::array<std::vector<unsigned>, 2> results;
    for (unsigned mode = 0; mode < 2; ++mode) {
        const auto pipeline = require(device.compile(merge, {.optimize_ir = mode != 0u}));
        run(device, pipeline(dynamic, merged), unsigned(values.size()));
        results[mode] = require(merged.download());
    }
    check(results[0] == results[1], "a shared snapshot retained only one branch's refined floating facts");
}
void versioned_floating_consumers(const Device &device) {
    const auto zeros = require(device.create_immutable_buffer<float>(std::array{0.f}));
    const auto tiny = require(device.create_immutable_buffer<float>(std::array{std::numeric_limits<float>::min()}));
    const auto output = device.create_buffer<uint2>(1);
    Kernel1D downstream = [zeros](BufferWrite<uint2> out) {
        const auto one = runes::exp(zeros->read(0u));
        const auto underflow = (one * std::numeric_limits<float>::min()) * .5f;
        out.write(0u, make_uint2(bitcast<unsigned>(underflow * 0x1p100f), 0u));
    };
    Kernel1D later_store = [zeros, tiny](BufferWrite<uint2> out) {
        Var<float> state = tiny->read(0u);
        const auto earlier = (state.load() * .5f) * 0x1p100f;
        state.store(runes::exp(zeros->read(0u)));
        out.write(0u, make_uint2(bitcast<unsigned>(earlier), bitcast<unsigned>(state.load())));
    };
    Kernel1D after_loop = [zeros](BufferWrite<uint2> out) {
        Var<float> state = runes::exp(zeros->read(0u));
        for_(2u, [&](UInt) { state.store(runes::exp(zeros->read(0u))); });
        const auto underflow = (state.load() * std::numeric_limits<float>::min()) * .5f;
        out.write(0u, make_uint2(bitcast<unsigned>(underflow * 0x1p100f), 0u));
    };
    auto verify = [&](const auto &kernel, bool later) {
        std::array<std::vector<uint2>, 2> results;
        for (unsigned mode = 0; mode < 2; ++mode) {
            const auto pipeline = require(device.compile(kernel, {.optimize_ir = mode != 0u}));
            if (mode) {
                const auto exp_count = std::count_if(
                    pipeline.prepared_ir()->nodes.begin(), pipeline.prepared_ir()->nodes.end(), [](const auto &node) {
                        return node.kind == ir::NodeKind::intrinsic && node.intrinsic == runes::IntrinsicOp::exp;
                    });
                check(later ? exp_count == 0 : exp_count != 0,
                      later ? "an earlier snapshot acquired a future store's floating dependencies"
                            : "a proven exp result exposed its downstream underflow chain to constant evaluation");
            }
            run(device, pipeline(output), 1u);
            results[mode] = require(output.download());
        }
        check(results[0] == results[1], "versioned floating protection changed native underflow behavior");
    };
    verify(downstream, false);
    verify(later_store, true);
    verify(after_loop, false);
}
void loop_origin_closure(const Device &device) {
    constexpr float tiny = std::numeric_limits<float>::min();
    const auto values = require(device.create_immutable_buffer<float>(std::array{tiny, tiny * 2.f}));
    const auto output = device.create_buffer<unsigned>(1);
    Kernel1D kernel = [values](BufferWrite<unsigned> out) {
        Var<float> first = values->read(0u), second = values->read(0u);
        const auto third = values->read(1u) * .5f;
        for_(16u, [&](UInt) {
            first.store(second.load());
            second.store(third);
        });
        out.write(0u, bitcast<unsigned>((first.load() * .5f) * 0x1p100f));
    };
    std::array<std::vector<unsigned>, 2> results;
    for (unsigned mode = 0; mode < 2; ++mode) {
        const auto pipeline = require(device.compile(kernel, {.optimize_ir = mode != 0u}));
        if (mode)
            for (const auto &node : pipeline.prepared_ir()->nodes)
                check(node.kind != ir::NodeKind::constant || node.type.scalar != runes::ScalarKind::f32 ||
                          node.immediate[0] != 0x00800000u,
                      "equal loop values hid a later iteration's floating dependency");
        run(device, pipeline(output), 1u);
        results[mode] = require(output.download());
    }
    check(results[0] == results[1], "loop source convergence changed native underflow behavior");
}
void unrolled_float_snapshots(const Device &device) {
    const auto values = require(device.create_immutable_buffer<float>(std::array{std::numeric_limits<float>::min()}));
    const auto output = device.create_buffer<unsigned>(1);
    Kernel1D kernel = [values](BufferWrite<unsigned> out) {
        PrivateArray<float> stored{1};
        for_(1u, [&](UInt) {
            const auto snapshot = values->read(0u);
            stored.write(0u, snapshot);
        });
        out.write(0u, bitcast<unsigned>((stored.read(0u) * .5f) * 0x1p100f));
    };
    std::array<std::vector<unsigned>, 2> results;
    for (unsigned mode = 0; mode < 2; ++mode) {
        const auto pipeline = require(device.compile(kernel, {.optimize_ir = mode != 0u, .max_growth_percent = 1000}));
        if (mode) {
            for (const auto &node : pipeline.prepared_ir()->nodes)
                check(node.kind != ir::NodeKind::constant || node.type != runes::type_of<float>() ||
                          node.immediate[0] != 0x00800000u,
                      "unrolling a local snapshot exposed its protected floating value");
            for (const auto &block : pipeline.prepared_ir()->blocks)
                for (const auto &statement : block.statements)
                    check(statement.kind != ir::StatementKind::for_, "snapshot fixture did not exercise unrolling");
        }
        run(device, pipeline(output), 1u);
        results[mode] = require(output.download());
    }
    check(results[0] == results[1], "unrolled snapshot protection changed native underflow behavior");
}
void unrolled_float_conversions(const Device &device) {
    const auto bounds = require(device.create_immutable_buffer<unsigned>(std::array{1u, 0x00800000u}));
    const auto output = device.create_buffer<unsigned>(1);
    for (const bool raw_bits : {false, true}) {
        Kernel1D kernel = [bounds, raw_bits](BufferWrite<unsigned> out) {
            for_(bounds->read(0u), [&](UInt i) {
                const auto offset = bounds->read(raw_bits ? 1u : 0u);
                const auto value =
                    raw_bits ? bitcast<float>(i + offset) : cast<float>(i + offset) * std::numeric_limits<float>::min();
                out.write(i, bitcast<unsigned>((value * .5f) * 0x1p100f));
            });
        };
        std::array<std::vector<unsigned>, 2> results;
        for (unsigned mode = 0; mode < 2; ++mode) {
            const auto pipeline =
                require(device.compile(kernel, {.optimize_ir = mode != 0u, .max_growth_percent = 1000}));
            if (mode) {
                bool retained_loop = false;
                for (const auto &block : pipeline.prepared_ir()->blocks)
                    for (const auto &statement : block.statements)
                        retained_loop |= statement.kind == ir::StatementKind::for_;
                if (!retained_loop)
                    std::cerr << "raw_bits=" << raw_bits << '\n'
                              << ir::dump(*runes::test::executable_ptr(kernel)) << '\n'
                              << ir::dump(*pipeline.prepared_ir()) << '\n';
                check(retained_loop, "an unmodeled floating conversion lost its runtime induction source");
            }
            run(device, pipeline(output), 1u);
            results[mode] = require(output.download());
        }
        check(results[0] == results[1], "unrolling an integer-to-float path changed native underflow behavior");
    }
}
} // namespace
int main(int argc, char **argv) {
    try {
        auto device = tests::create_device(argc > 1 ? argv[1] : "");
        if (!device) {
            std::cerr << device.error().describe() << '\n';
            return device.error().code == ErrorCode::backend_unavailable ? 77 : 1;
        }
        strict_snapshots(*device);
        immutable_reads(*device);
        mutable_reads(*device);
        ordinary_reads(*device);
        protected_runtime_reuse(*device);
        nested_alias_epochs(*device);
        conditional_float_facts(*device);
        merged_float_facts(*device);
        versioned_floating_consumers(*device);
        loop_origin_closure(*device);
        unrolled_float_snapshots(*device);
        unrolled_float_conversions(*device);
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
