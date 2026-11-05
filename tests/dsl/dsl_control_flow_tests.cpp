#include "../common/recording.hpp"
#include "../common/backend_device.hpp"
#include "../common/msl_local_cases.hpp"
#include <runes/runtime/kernel.hpp>
#ifdef RUNES_TEST_VULKAN
#include <runes/codegen/spirv.hpp>
#endif

#include <array>
#include <iostream>
#include <sstream>

using namespace runes;

namespace {
void check(bool condition, const char *message) {
    if (!condition) {
        throw std::runtime_error{message};
    }
}
void check_values(const std::vector<std::uint32_t> &actual, const std::vector<std::uint32_t> &expected,
                  const char *message) {
    if (actual == expected) {
        return;
    }
    std::ostringstream detail;
    detail << message << "; actual={";
    for (std::size_t i = 0; i < actual.size(); ++i) {
        if (i != 0u) {
            detail << ", ";
        }
        detail << actual[i];
    }
    detail << "}, expected={";
    for (std::size_t i = 0; i < expected.size(); ++i) {
        if (i != 0u) {
            detail << ", ";
        }
        detail << expected[i];
    }
    detail << '}';
    throw std::runtime_error{detail.str()};
}
template <typename T> T require(std::expected<T, Error> result) {
    if (!result) {
        throw std::runtime_error{result.error().describe()};
    }
    return std::move(*result);
}
void require(std::expected<void, Error> result) {
    if (!result) {
        throw std::runtime_error{result.error().describe()};
    }
}

template <typename Condition>
concept AcceptsWhileCondition = requires(Condition &condition) { while_(condition, [] {}); };
static_assert(!AcceptsWhileCondition<Bool>);
static_assert(!AcceptsWhileCondition<Value<bool>>);

template <typename Kernel> std::vector<std::uint32_t> run(Device &device, const Kernel &kernel, std::size_t count) {
    check(!kernel.build_error(), "control-flow kernel did not record");
    require(ir::validate(runes::tests::executable(kernel)));
    auto output = device.create_buffer<std::uint32_t>(count);
    auto pipeline = require(device.compile(kernel));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(output), 1u, 1u));
    require(require(device.submit(std::move(commands))).wait());
    return require(output.download());
}

void raw_for_values(Device &device) {
    // Exercise ordinary/SIMD lowering and barrier continuations, with and
    // without optimization. The loops mutate the upper bound and induction local.
    for (const bool barriers : {false, true}) {
        auto function = std::make_shared<ast::Function>();
        function->blocks.push_back({.id = 0});
        function->parameters = {
            {"out", runes::ParameterKind::buffer, runes::type_of<std::uint32_t>(), runes::ResourceAccess::write}};
        dsl::detail::Recorder b{function};
        const auto type = runes::type_of<std::uint32_t>();
        auto literal = [&](unsigned value) { return b.literal(type, {value, 0, 0, 0}); };
        for (unsigned test = 0; test != 2; ++test) {
            const auto end = b.local(type, literal(test == 0 ? 3 : 5), {});
            const auto count = b.local(type, literal(0), {});
            const auto counter = b.append_node({.kind = ast::ExpressionKind::local, .type = type});
            const auto body = b.create_block();
            b.append_statement(
                {.kind = ast::StatementKind::for_, .operands = {counter, literal(0), end, literal(1)}, .body = body});
            b.push_block(body);
            if (barriers) b.barrier({});
            b.assign(count, b.binary(runes::BinaryOp::add, count, literal(1), type), {});
            if (test == 0) b.assign(end, b.binary(runes::BinaryOp::subtract, end, literal(1), type), {});
            if (test == 1) b.assign(counter, b.binary(runes::BinaryOp::add, counter, literal(1), type), {});
            // Continue must still evaluate the current induction and step.
            b.append_statement({.kind = ast::StatementKind::continue_});
            b.pop_block();
            b.buffer_write(
                0,
                b.binary(runes::BinaryOp::add, b.builtin(ast::ExpressionKind::dispatch_id, 0), literal(test * 4), type),
                count, {});
        }
        const auto kernel = require(Kernel::create(b.recording()));
        for (const bool optimized : {false, true}) {
            auto output = device.create_buffer<std::uint32_t>(8);
            auto pipeline = require(device.compile(kernel, {.initial_threadgroup = {4, 1, 1}, .optimize_ir = optimized}));
            std::array bindings{output.binding()};
            CommandEncoder commands;
            require(commands.dispatch(require(pipeline.bind(bindings)), 4u, 4u));
            require(require(device.submit(std::move(commands))).wait());
            check_values(require(output.download()), {2, 2, 2, 2, 3, 3, 3, 3},
                         "raw for operands did not use current values");
        }
    }
}

void predicate_recording_and_execution(Device &device) {
    unsigned predicate_recordings = 0u, body_recordings = 0u;
    Kernel1D kernel = [&](BufferWrite<std::uint32_t> output) {
        Var<std::uint32_t> index = 0u, comparisons = 0u;
        while_(
            [&] {
                ++predicate_recordings;
                comparisons.store(comparisons.load() + (1u));
                return index.load() < 4u;
            },
            [&] {
                ++body_recordings;
                index.store(index.load() + (1u));
            });
        output.write(def(0u), index.load());
        output.write(def(1u), comparisons.load());
    };
    check(predicate_recordings == 1u && body_recordings == 1u,
          "while predicate/body must each be recorded exactly once");
    check(run(device, kernel, 2) == std::vector<std::uint32_t>{4u, 5u},
          "while predicate must execute N+1 times for N completed iterations");

    Kernel1D empty = [](BufferWrite<std::uint32_t> output) {
        Var<std::uint32_t> comparisons = 0u, bodies = 0u;
        while_(
            [&] {
                comparisons.store(comparisons.load() + (1u));
                return def(false);
            },
            [&] { bodies.store(bodies.load() + (1u)); });
        output.write(def(0u), comparisons.load());
        output.write(def(1u), bodies.load());
    };
    check(run(device, empty, 2) == std::vector<std::uint32_t>{1u, 0u},
          "false initial predicate must execute once without entering the body");
}

void nested_continue_and_break(Device &device) {
    Kernel1D kernel = [](BufferWrite<std::uint32_t> output) {
        Var<std::uint32_t> outer = 0u, outer_tests = 0u, inner_tests = 0u, sum = 0u;
        while_(
            [&] {
                outer_tests.store(outer_tests.load() + (1u));
                return outer.load() < 3u;
            },
            [&] {
                outer.store(outer.load() + (1u));
                Var<std::uint32_t> inner = 0u;
                while_(
                    [&] {
                        inner_tests.store(inner_tests.load() + (1u));
                        return inner.load() < 5u;
                    },
                    [&] {
                        inner.store(inner.load() + (1u));
                        if_(inner.load() == 2u, [&] { continue_(); });
                        if_(inner.load() == 4u, [&] { break_(); });
                        sum.store(sum.load() + (outer.load() * 10u + inner.load()));
                    });
                if_(outer.load() == 2u, [&] { continue_(); });
                sum.store(sum.load() + (100u));
            });
        output.write(def(0u), outer_tests.load());
        output.write(def(1u), inner_tests.load());
        output.write(def(2u), sum.load());
    };
    check_values(run(device, kernel, 3), {4u, 12u, 332u},
                 "continue did not refresh the predicate or nested break escaped its own loop");
}

void branch_condition_values(Device &device) {
    Kernel1D kernel = [](BufferWrite<std::uint32_t> output) {
        Var<std::uint32_t> source = 1u, reused_hits = 0u;
        const auto reused = source.load() == 1u;
        if_(reused, [&] { reused_hits.store(reused_hits.load() + (1u)); });
        source.store(2u);
        if_(reused, [&] { reused_hits.store(reused_hits.load() + (2u)); });
        output.write(0u, reused_hits.load());

        Var<std::uint32_t> snapshot_source = 1u, snapshot_hits = 0u;
        const auto snapshot = snapshot_source.load() == 1u;
        snapshot_source.store(2u);
        if_(snapshot, [&] { snapshot_hits.store(snapshot_hits.load() + (1u)); });
        output.write(1u, snapshot_hits.load());

        Var<std::uint32_t> then_read = 0u;
        const auto then_condition = def(true);
        if_else(
            then_condition, [&] { then_read.store(cast<std::uint32_t>(then_condition)); },
            [&] { then_read.store(100u); });
        output.write(2u, then_read.load());

        Var<std::uint32_t> else_read = 0u;
        const auto else_condition = def(false);
        if_else(
            else_condition, [&] { else_read.store(100u); },
            [&] { else_read.store(cast<std::uint32_t>(else_condition) + 10u); });
        output.write(3u, else_read.load());

        // The assignment targets are the only uses besides the if conditions.
        // They still require each condition's local declaration to survive.
        Var<std::uint32_t> then_assignment = 0u;
        Var<bool> assigned_in_then = def(true);
        if_else(
            assigned_in_then.load(),
            [&] {
                assigned_in_then.store(false);
                then_assignment.store(7u);
            },
            [&] { then_assignment.store(100u); });
        output.write(4u, then_assignment.load());

        Var<std::uint32_t> else_assignment = 0u;
        Var<bool> assigned_in_else = def(false);
        if_else(
            assigned_in_else.load(), [&] { else_assignment.store(100u); },
            [&] {
                assigned_in_else.store(true);
                else_assignment.store(9u);
            });
        output.write(5u, else_assignment.load());
    };
    check_values(run(device, kernel, 6), {3u, 1u, 1u, 10u, 7u, 9u},
                 "branch conditions lost reuse, snapshot, or branch-local read/write semantics");
}

void branch_predicate_effects(Device &device) {
    Kernel1D kernel = [](BufferReadWrite<std::uint32_t> output) {
        output.write(0u, 0u);
        Var<std::uint32_t> selected = 0u;
        if_else(
            output.atomic_fetch_add(0u, 1u) == 0u, [&] { selected.store(selected.load() + (1u)); },
            [&] { selected.store(selected.load() + (100u)); });
        if_else(
            output.atomic_fetch_add(0u, 1u) == 0u, [&] { selected.store(selected.load() + (1000u)); },
            [&] { selected.store(selected.load() + (10u)); });
        output.write(1u, selected.load());
    };
    check_values(run(device, kernel, 2), {2u, 11u},
                 "each branch predicate must evaluate its atomic effect exactly once");
}

void local_lifetimes(Device &device) {
    Kernel1D kernel = [](BufferWrite<std::uint32_t> output) {
        const auto values = tests::local_lifetime_values();
        output.write(0u, cast<std::uint32_t>(dsl::extract<0u>(values)));
        output.write(1u, cast<std::uint32_t>(dsl::extract<1u>(values)));
        output.write(2u, cast<std::uint32_t>(dsl::extract<2u>(values)));
        output.write(3u, cast<std::uint32_t>(dsl::extract<3u>(values)));
    };
    check_values(run(device, kernel, 4), {0u, 12u, 18u, 4u},
                 "local initialization or integer-condition loop changed across iterations");
}

void snapshots_and_atomic_lifetimes(Device &device) {
    Kernel1D kernel = [](BufferReadWrite<std::uint32_t> output) {
        output.write(0u, 7u);
        const auto snapshot = output.read(0u);
        output.write(0u, 99u);
        output.write(1u, snapshot);
        output.write(2u, 0u);
        Var<std::uint32_t> old_sum = 0u, reused_sum = 0u;
        for_(4u, [&](auto iteration) {
            if_(iteration == 1u, [&] { continue_(); });
            const auto previous = output.atomic_fetch_add(2u, 1u);
            old_sum.store(old_sum.load() + (previous));
            reused_sum.store(reused_sum.load() + (previous + previous));
        });
        // A declaration at function entry must not execute this skipped effect.
        if_(def(false), [&] {
            const auto skipped = output.atomic_fetch_add(2u, 100u);
            old_sum.store(old_sum.load() + (skipped));
        });
        output.write(3u, old_sum.load());
        output.write(4u, reused_sum.load());
    };
    check_values(run(device, kernel, 5), {99u, 7u, 3u, 3u, 6u},
                 "buffer snapshots or atomic execution counts changed when declarations moved");
}

void for_bounds_are_snapshots(Device &device) {
    Kernel1D kernel = [](BufferWrite<std::uint32_t> output) {
        Var<std::uint32_t> begin = 2u, end = 5u, iterations = 0u, sum = 0u;
        for_(begin.load(), end.load(), [&](auto index) {
            begin.store(100u);
            end.store(0u);
            iterations.store(iterations.load() + (1u));
            sum.store(sum.load() + (index));
        });
        output.write(def(0u), iterations.load());
        output.write(def(1u), sum.load());

        Var<std::uint32_t> stride_sum = 0u;
        for_(1u, 8u, 2u, [&](auto index) { stride_sum.store(stride_sum.load() + index); });
        output.write(def(2u), stride_sum.load());

        Var<std::uint32_t> outer = 0u, nested_sum = 0u;
        while_([&] { return outer.load() < 3u; },
               [&] {
                   outer.store(outer.load() + (1u));
                   Var<std::uint32_t> nested_end = outer.load();
                   for_(nested_end.load(), [&](auto index) {
                       nested_end.store(0u);
                       nested_sum.store(nested_sum.load() + (index + 1u));
                   });
               });
        output.write(def(3u), nested_sum.load());
    };
    check(run(device, kernel, 4) == std::vector<std::uint32_t>{3u, 9u, 16u, 10u},
          "for bounds must freeze at each loop entry while preserving a literal step");
}

void eager_boolean_values(Device &device) {
    Kernel1D kernel = [](BufferWrite<std::uint32_t> output) {
        Var<std::uint32_t> evaluations = 0u;
        const auto evaluate = [&](bool result) {
            evaluations.store(evaluations.load() + (1u));
            return def(result);
        };
        const auto conjunction = evaluate(false) & evaluate(true);
        const auto disjunction = evaluate(true) | evaluate(false);
        output.write(def(0u), evaluations.load());
        output.write(def(1u), cast<std::uint32_t>(conjunction));
        output.write(def(2u), cast<std::uint32_t>(disjunction));
    };
    check(run(device, kernel, 3) == std::vector<std::uint32_t>{4u, 0u, 1u},
          "scalar boolean & and | must evaluate both operands and retain their values");
}

void local_assignment_selections(Device &device) {
    Kernel1D kernel = [](BufferWrite<std::uint32_t> output) {
        const auto id = dispatch_id().x;
        Var<std::uint32_t> value = 0u;
        if_(id % 2u == 0u, [&] { value.store(1u); });
        if_else(id % 3u == 0u, [&] { value.store(value.load() + 2u); }, [] {});
        if_else(id % 5u == 0u, [&] { value.store(value.load() + 4u); }, [&] { value.store(value.load() + 8u); });
        output.write(id, value.load());
    };
#ifdef RUNES_TEST_VULKAN
    const auto artifact = require(codegen::compile_spirv(runes::tests::executable(kernel)));
    std::istringstream instructions{artifact.assembly};
    unsigned labels = 0, selects = 0;
    for (std::string line; std::getline(instructions, line);) {
        labels += line.find("OpLabel") != std::string::npos;
        selects += line.find("OpSelect ") != std::string::npos;
    }
    check(labels == 3u && selects == 3u, "simple local assignments were not lowered to selections without branches");
#endif
    constexpr unsigned count = 17u, group = 8u;
    auto output = device.create_buffer<std::uint32_t>(count);
    auto pipeline = require(device.compile(kernel, {.initial_threadgroup = {group, 1, 1}}));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(output), count, group));
    require(require(device.submit(std::move(commands))).wait());
    const auto values = require(output.download());
    for (unsigned id = 0; id < count; ++id)
        check(values[id] == (id % 2u == 0u ? 1u : 0u) + (id % 3u == 0u ? 2u : 0u) + (id % 5u == 0u ? 4u : 8u),
              "single-arm branch or partial dispatch changed output");
}

void guarded_operations(Device &device) {
    Kernel1D kernel = [](BufferReadWrite<std::uint32_t> memory, BufferWrite<std::uint32_t> output) {
        const auto id = dispatch_id().x;
        Var<std::uint32_t> read = 7u, quotient = 0u, previous = 99u, hash = 0u;
        if_(id != 0u, [&] { read.store(memory.read(id)); });
        if_else(id != 0u, [&] { quotient.store(42u / id); }, [] {});
        if_else(id == 0u, [&] { previous.store(memory.atomic_fetch_add(0u, 1u)); }, [&] { previous.store(98u); });
        if_(id == 0u, [&] {
            std::vector<UInt> values{id};
            for (unsigned i = 0; i < 20u; ++i) values.push_back(values.back() * 1664525u + 1013904223u);
            hash.store(values.back());
        });
        output.write(id * 4u, read.load());
        output.write(id * 4u + 1u, quotient.load());
        output.write(id * 4u + 2u, previous.load());
        output.write(id * 4u + 3u, hash.load());
    };
#ifdef RUNES_TEST_VULKAN
    const auto artifact = require(codegen::compile_spirv(runes::tests::executable(kernel)));
    std::istringstream instructions{artifact.assembly};
    unsigned labels = 0;
    for (std::string line; std::getline(instructions, line);) labels += line.find("OpLabel") != std::string::npos;
    // Entry + dispatch guard + three one-arm selections + one two-arm selection.
    check(labels == 12u, "guarded/expensive operations were speculated or empty else blocks were retained");
#endif
    constexpr unsigned count = 17u, group = 8u;
    std::array<std::uint32_t, count> initial;
    for (unsigned i = 0; i < count; ++i) initial[i] = 100u + i;
    auto memory = device.create_buffer<std::uint32_t>(count);
    auto output = device.create_buffer<std::uint32_t>(count * 4u);
    require(memory.upload(std::span<const std::uint32_t>{initial}));
    auto pipeline = require(device.compile(kernel, {.initial_threadgroup = {group, 1, 1}}));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(memory, output), count, group));
    require(require(device.submit(std::move(commands))).wait());
    const auto values = require(output.download());
    const auto stored = require(memory.download());
    std::uint32_t expected_hash = 0;
    for (unsigned i = 0; i < 20u; ++i) expected_hash = expected_hash * 1664525u + 1013904223u;
    for (unsigned i = 0; i < count; ++i) {
        check(values[i * 4u] == (i ? initial[i] : 7u) && values[i * 4u + 1u] == (i ? 42u / i : 0u) &&
                  values[i * 4u + 2u] == (i ? 98u : 100u) && values[i * 4u + 3u] == (i ? 0u : expected_hash),
              "guarded load/divide/atomic/hash changed");
        check(stored[i] == initial[i] + (i == 0u), "guarded atomic executed an extra time");
    }
}

void vector_selection_bits(Device &device) {
    Kernel1D kernel = [](BufferWrite<std::uint32_t> output) {
        const auto id = dispatch_id().x;
        Var<runes::float3> selected = runes::float3{};
        if_else(
            id % 2u == 0u,
            [&] {
                selected.store(make_float3(bitcast<float>(def(0x80000000u)), bitcast<float>(def(0x7fc12345u)),
                                           bitcast<float>(def(1u))));
            },
            [&] {
                selected.store(make_float3(bitcast<float>(def(0u)), bitcast<float>(def(0xffc12345u)),
                                           bitcast<float>(def(0x7f800000u))));
            });
        output.write(id * 3u, bitcast<std::uint32_t>(extract<0>(selected.load())));
        output.write(id * 3u + 1u, bitcast<std::uint32_t>(extract<1>(selected.load())));
        output.write(id * 3u + 2u, bitcast<std::uint32_t>(extract<2>(selected.load())));
    };
#ifdef RUNES_TEST_VULKAN
    const auto artifact = require(codegen::compile_spirv(runes::tests::executable(kernel)));
    check(artifact.assembly.find("OpSelect %v3float") != std::string::npos,
          "vector local assignment did not use OpSelect");
#endif
    auto output = device.create_buffer<std::uint32_t>(6);
    auto pipeline = require(device.compile(kernel, {.initial_threadgroup = {8, 1, 1}}));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(output), 2u, 8u));
    require(require(device.submit(std::move(commands))).wait());
    check_values(require(output.download()), {0x80000000u, 0x7fc12345u, 1u, 0u, 0xffc12345u, 0x7f800000u},
                 "vector selection changed raw bits");
}
void negate_selection_bits(Device &device) {
    // The reference keeps the same native negation behind control flow. Its
    // observable integer witness prevents single-assignment if-conversion.
    // Compare against that backend's original operation, not a new host IEEE
    // payload/denormal contract: native negation already has backend limits.
    const auto make_kernel = [](bool reference) {
        return Kernel1D{[reference](BufferRead<std::uint32_t> input, BufferWrite<std::uint32_t> output) {
            const auto id = dispatch_id().x;
            const auto bits = input.read(id);
            const auto x = bitcast<float>(bits);
            const auto condition = id % 2u == 0u;
            Var<std::uint32_t> witness = 0u;
            const auto mark_reference_arm = [&] {
                if (reference) witness.store(witness.load() + 1u);
            };
            Var<float> absolute = x;
            if_(x < 0.f, [&] {
                absolute.store(-x);
                mark_reference_arm();
            });
            output.write(id * 9u, bitcast<std::uint32_t>(absolute.load()));
            Var<float> source = x, result = 0.f;
            const auto saved = source.load();
            if_else(
                condition,
                [&] {
                    result.store(-saved);
                    mark_reference_arm();
                },
                [&] {
                    result.store(saved);
                    mark_reference_arm();
                });
            source.store(bitcast<float>(bits ^ 0x12345678u));
            output.write(id * 9u + 1u, bitcast<std::uint32_t>(result.load()));
            output.write(id * 9u + 2u, bitcast<std::uint32_t>(source.load()));
            Var<runes::float3> vector = make_float3(x, bitcast<float>(bits ^ 0x80000000u), x);
            if_(condition, [&] {
                vector.store(-vector.load());
                mark_reference_arm();
            });
            output.write(id * 9u + 3u, bitcast<std::uint32_t>(extract<0>(vector.load())));
            output.write(id * 9u + 4u, bitcast<std::uint32_t>(extract<1>(vector.load())));
            output.write(id * 9u + 5u, bitcast<std::uint32_t>(extract<2>(vector.load())));
            Var<float> mutable_source = x, mutable_result = x;
            if_(condition, [&] {
                mutable_source.store(-mutable_source.load());
                mutable_result.store(mutable_source.load());
            });
            output.write(id * 9u + 6u, bitcast<std::uint32_t>(mutable_result.load()));
            Var<float> guarded = x;
            if_(condition, [&] { guarded.store(-bitcast<float>(input.read(id))); });
            output.write(id * 9u + 7u, bitcast<std::uint32_t>(guarded.load()));
            output.write(id * 9u + 8u, witness.load());
        }};
    };
    auto reference = make_kernel(true), selected = make_kernel(false);
#ifdef RUNES_TEST_VULKAN
    const auto count_op = [](const std::string &source, std::string_view operation) {
        std::size_t count = 0, at = 0;
        while ((at = source.find(operation, at)) != std::string::npos) {
            ++count;
            at += operation.size();
        }
        return count;
    };
    const auto old_source = require(codegen::compile_spirv(runes::tests::executable(reference)));
    const auto new_source = require(codegen::compile_spirv(runes::tests::executable(selected)));
    check(count_op(old_source.assembly, "OpSelectionMerge") == 6u &&
              count_op(new_source.assembly, "OpSelectionMerge") == 3u,
          "native negate selection or its control-flow reference changed");
    check(count_op(old_source.assembly, "OpFNegate") == 5u && count_op(new_source.assembly, "OpFNegate") == 5u,
          "selection changed native negate lowering");
    const auto fast = require(codegen::compile_spirv(runes::tests::executable(selected), {.fast_math = true}));
    check(count_op(fast.assembly, "OpSelectionMerge") == 6u && count_op(fast.assembly, "OpFNegate") == 5u,
          "fast-math negation/control flow changed");
    Kernel1D rejected = [](BufferRead<float> input, BufferWrite<float> output) {
        const auto id = dispatch_id().x;
        const auto x = input.read(id);
        Var<float> a = x, b = x;
        if_(id == 0u, [&] { a.store(-input.read(id)); });
        if_(id == 0u, [&] {
            a.store(-a.load());
            b.store(a.load());
        });
        if_(id == 0u, [&] { b.store(x * x); });
        const auto column = make_float3(x, x, x);
        const auto matrix = make_float3x3(column, column, column);
        if_(id == 0u, [&] { b.store(extract<0>(extract<0>(-matrix))); });
        output.write(id, b.load());
    };
    const auto guarded = require(codegen::compile_spirv(runes::tests::executable(rejected)));
    check(count_op(guarded.assembly, "OpSelectionMerge") == 5u && count_op(guarded.assembly, "OpFSub") == 3u,
          "resource reads, mutable sequences, FP multiply or matrix negate were speculated");
#endif
    constexpr std::array patterns{0u,          0x80000000u, 1u,          0x80000001u, 0x007fffffu, 0x807fffffu,
                                  0x00800000u, 0x80800000u, 0x3f800000u, 0xbf800000u, 0x7f7fffffu, 0xff7fffffu,
                                  0x7f800000u, 0xff800000u, 0x7fc12345u, 0xffc54321u, 0x7f812345u, 0xff812345u};
    std::vector<std::uint32_t> words;
    for (const auto bits : patterns) {
        words.push_back(bits);
        words.push_back(bits);
    }
    auto input = require(device.create_buffer<std::uint32_t>(std::span<const std::uint32_t>{words}));
    auto old_output = device.create_buffer<std::uint32_t>(words.size() * 9u);
    auto new_output = device.create_buffer<std::uint32_t>(words.size() * 9u);
    const CompileOptions options{.initial_threadgroup = {8, 1, 1}, .optimize_ir = false};
    auto old_pipeline = require(device.compile(reference, options));
    auto new_pipeline = require(device.compile(selected, options));
    CommandEncoder commands;
    require(commands.dispatch(old_pipeline(input, old_output), static_cast<std::uint32_t>(words.size()), 8u));
    require(commands.dispatch(new_pipeline(input, new_output), static_cast<std::uint32_t>(words.size()), 8u));
    require(require(device.submit(std::move(commands))).wait());
    const auto old_values = require(old_output.download()), new_values = require(new_output.download());
    for (std::size_t i = 0; i < words.size(); ++i) {
        for (unsigned lane = 0; lane < 8; ++lane)
            check(old_values[i * 9u + lane] == new_values[i * 9u + lane],
                  "native negate if-conversion changed scalar/vector/snapshot bits");
        const auto bits = words[i], magnitude = bits & 0x7fffffffu;
        const bool negative = (bits & 0x80000000u) && magnitude && magnitude <= 0x7f800000u;
        check(old_values[i * 9u + 8u] == static_cast<unsigned>(negative) + 1u + (i % 2u == 0u) &&
                  new_values[i * 9u + 8u] == 0u,
              "control-flow reference did not execute its original arms");
        check(new_values[i * 9u + 2u] == (bits ^ 0x12345678u), "negate selection changed a subsequent mutable store");
    }
}

} // namespace

int main(int argc, char **argv) {
    try {
        auto selected = tests::create_device(argc > 1 ? argv[1] : "");
        if (!selected) {
            std::cerr << selected.error().describe() << '\n';
            return selected.error().code == ErrorCode::backend_unavailable ? 77 : 1;
        }
        local_assignment_selections(*selected);
        guarded_operations(*selected);
        vector_selection_bits(*selected);
        negate_selection_bits(*selected);
        predicate_recording_and_execution(*selected);
        nested_continue_and_break(*selected);
        branch_condition_values(*selected);
        branch_predicate_effects(*selected);
        local_lifetimes(*selected);
        snapshots_and_atomic_lifetimes(*selected);
        for_bounds_are_snapshots(*selected);
        raw_for_values(*selected);
        eager_boolean_values(*selected);
        std::cout << "DSL predicate, snapshot bounds and nested control flow passed\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
