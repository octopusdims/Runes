#include "../common/recording.hpp"
#include "../common/backend_device.hpp"
#include <runes/compute.hpp>
#ifdef RUNES_TEST_MSL
#include <runes/codegen/msl.hpp>
#endif
#ifdef RUNES_TEST_SPIRV
#include <runes/codegen/spirv.hpp>
#endif
#include <array>
#include <iostream>
#include <span>
#include <stdexcept>
#include <vector>

using namespace runes;
namespace {
void check(bool condition, const char *message) {
    if (!condition) throw std::runtime_error{message};
}
template <class T> T take(std::expected<T, Error> result) {
    if (!result) throw std::runtime_error{result.error().describe()};
    return std::move(*result);
}
void take(std::expected<void, Error> result) {
    if (!result) throw std::runtime_error{result.error().describe()};
}
void submit(Device &device, CommandEncoder encoder) { take(take(device.submit(std::move(encoder))).wait()); }

void boolean_shared_snapshots(Device &device) {
    Kernel1D kernel = [](BufferWrite<uint4> out) {
        ThreadgroupArray<bool, 4> scalar;
        ThreadgroupArray<bool2, 4> pairs;
        ThreadgroupArray<bool3, 4> triples;
        ThreadgroupArray<bool4, 4> quads;
        const auto lane = thread_id().x;
        for_(3u, [&](UInt round) {
            const auto a = (lane + round) % 2u, b = lane / 2u, c = round % 2u;
            const auto d = lane == 3u;
            scalar.write(lane, a != 0u);
            pairs.write(lane, cast<bool2>(make_uint2(a, b)));
            triples.write(lane, cast<bool3>(make_uint3(a, b, c)));
            quads.write(lane, cast<bool4>(make_uint4(a, b, c, cast<unsigned>(d))));
            threadgroup_barrier();
            const auto other = (lane + 1u) % 4u;
            const auto saved = scalar.read(other);
            const auto p = cast<uint2>(pairs.read(other));
            const auto t = cast<uint3>(triples.read(other));
            const auto q = cast<uint4>(quads.read(other));
            threadgroup_barrier();
            scalar.write(lane, false);
            pairs.write(lane, bool2{});
            triples.write(lane, bool3{});
            quads.write(lane, bool4{});
            threadgroup_barrier();
            out.write(round * 8u + dispatch_id().x,
                      make_uint4(cast<unsigned>(saved), extract<0>(p) + 2u * extract<1>(p),
                                 extract<0>(t) + 2u * extract<1>(t) + 4u * extract<2>(t),
                                 extract<0>(q) + 2u * extract<1>(q) + 4u * extract<2>(q) + 8u * extract<3>(q)));
        });
    };
#ifdef RUNES_TEST_MSL
    const auto msl = take(codegen::compile_msl(runes::tests::executable(kernel))).source;
    check(msl.find("threadgroup bool") == std::string::npos, "MSL emitted native shared boolean storage");
    for (const auto storage : {"uint ", "uint2 ", "uint3 ", "uint4 "})
        check(msl.find(std::string{"threadgroup "} + storage) != std::string::npos,
              "MSL did not retain a scalar/vector shared boolean storage shape");
#endif
    for (const bool optimize : {false, true}) {
        auto output = device.create_buffer<uint4>(24);
        const auto pipeline = take(device.compile(kernel, {.initial_threadgroup = {4, 1, 1}, .optimize_ir = optimize}));
        CommandEncoder encoder;
        take(encoder.dispatch(pipeline(output), 8u, 4u));
        submit(device, std::move(encoder));
        const auto actual = take(output.download());
        for (unsigned round = 0; round < 3; ++round)
            for (unsigned global = 0; global < 8; ++global) {
                const auto other = (global % 4u + 1u) % 4u;
                const auto a = (other + round) % 2u, b = other / 2u, c = round % 2u, d = unsigned(other == 3u);
                check(actual[round * 8 + global] ==
                          uint4{a, a + 2u * b, a + 2u * b + 4u * c, a + 2u * b + 4u * c + 8u * d},
                      "shared boolean barrier or snapshot changed a scalar/vector component");
            }
    }
}

void repeated_sync(Device &device) {
    // Bounds become uniform only after Callable expansion. Groups execute
    // different iteration counts, including zero; lanes within a group agree.
    Callable<std::uint32_t(std::uint32_t)> bound = [](UInt group) { return group % 4u; };
    Kernel1D kernel = [bound](Uniform<std::uint32_t> extra, BufferWrite<std::uint32_t> out) {
        ThreadgroupArray<std::uint32_t, 4> shared;
        Array<std::uint32_t, 2> saved;
        const auto lane = thread_id().x, global = dispatch_id().x;
        const auto rounds = bound(threadgroup_id().x) + extra.value();
        Var<std::uint32_t> value = global + 1u;
        saved.write(0u, global + 7u);
        for_(rounds, [&](UInt iteration) {
            shared.write(lane, value.load());
            threadgroup_barrier();
            const auto neighbor = shared.read((lane + 1u) % 4u);
            value.store(neighbor + iteration + saved.read(0u));
            threadgroup_barrier();
        });
        // Mixed nested and top-level synchronization uses the same lane state.
        shared.write(lane, value.load());
        threadgroup_barrier();
        out.write(global, shared.read(lane) + saved.read(0u));
    };
    for (const bool optimize : {false, true}) {
        const auto pipeline = take(device.compile(kernel, {.initial_threadgroup = {4, 1, 1}, .optimize_ir = optimize}));
        auto output = device.create_buffer<std::uint32_t>(16);
        for (const auto extra : {0u, 1u, 3u}) {
            auto parameter = device.create_uniform(extra);
            CommandEncoder encoder;
            take(encoder.dispatch(pipeline(parameter, output), 16u, 4u));
            submit(device, std::move(encoder));
            const auto actual = take(output.download());
            for (std::uint32_t group = 0; group < 4; ++group) {
                std::array<std::uint32_t, 4> value{};
                for (std::uint32_t lane = 0; lane < 4; ++lane) value[lane] = group * 4 + lane + 1;
                for (std::uint32_t iteration = 0; iteration < group % 4 + extra; ++iteration) {
                    const auto previous = value;
                    for (std::uint32_t lane = 0; lane < 4; ++lane)
                        value[lane] = previous[(lane + 1) % 4] + iteration + group * 4 + lane + 7;
                }
                for (std::uint32_t lane = 0; lane < 4; ++lane)
                    check(actual[group * 4 + lane] == value[lane] + group * 4 + lane + 7,
                          "repeated barrier lost local/private/loop state");
            }
        }
        auto parameter = device.create_uniform(1u);
        CommandEncoder rejected;
        const auto partial = rejected.dispatch(pipeline(parameter, output), 15u, 4u);
        check(!partial && partial.error().code == ErrorCode::invalid_binding,
              "nested synchronization accepted a partial group");
        check(!device.submit(std::move(rejected)), "rejected partial dispatch recorded work");
    }
}

void uniform_branches_and_exits(Device &device) {
    Kernel1D kernel = [](BufferWrite<std::uint32_t> out) {
        ThreadgroupArray<std::uint32_t, 4> shared;
        const auto lane = thread_id().x, group = threadgroup_id().x;
        Var<std::uint32_t> value = dispatch_id().x;
        if_((group % 2u) == 0u, [&] {
            shared.write(lane, value.load() + 10u);
            threadgroup_barrier();
            value.store(shared.read(3u - lane));
            threadgroup_barrier();
        });
        Var<std::uint32_t> step = 0u;
        while_([&] { return step.load() < group % 3u; },
               [&] {
                   shared.write(lane, value.load());
                   threadgroup_barrier();
                   value.store(shared.read((lane + 1u) % 4u) + 1u);
                   step.store(step.load() + 1u);
                   threadgroup_barrier();
               });
        for_(4u, [&](UInt iteration) {
            if_(iteration == 1u, [&] { continue_(); });
            if_(iteration == 3u, [&] { break_(); });
            shared.write(lane, value.load());
            threadgroup_barrier();
            value.store(shared.read(lane) + 2u);
            threadgroup_barrier();
        });
        out.write(dispatch_id().x, value.load());
    };
    auto pipeline = take(device.compile(kernel, {.initial_threadgroup = {4, 1, 1}}));
    auto output = device.create_buffer<std::uint32_t>(16);
    CommandEncoder encoder;
    take(encoder.dispatch(pipeline(output), 16u, 4u));
    submit(device, std::move(encoder));
    const auto actual = take(output.download());
    for (std::uint32_t group = 0; group < 4; ++group) {
        std::array<std::uint32_t, 4> values{};
        for (std::uint32_t lane = 0; lane < 4; ++lane)
            values[lane] = group * 4 + (group % 2 == 0 ? 3 - lane + 10 : lane);
        for (std::uint32_t iteration = 0; iteration < group % 3; ++iteration) {
            const auto previous = values;
            for (std::uint32_t lane = 0; lane < 4; ++lane) values[lane] = previous[(lane + 1) % 4] + 1;
        }
        for (std::uint32_t lane = 0; lane < 4; ++lane)
            check(actual[group * 4 + lane] == values[lane] + 4, "uniform branch/loop exit synchronization failed");
    }
}

void atomic_snapshot(Device &device) {
    Kernel1D kernel = [](BufferReadWrite<std::uint32_t> counter, BufferWrite<std::uint32_t> out) {
        for_(2u, [&](UInt iteration) {
            const auto ticket = counter.atomic_fetch_add(0u, 1u);
            threadgroup_barrier();
            out.write(dispatch_id().x * 2u + iteration, ticket);
            threadgroup_barrier();
        });
    };
    auto pipeline = take(device.compile(kernel, {.initial_threadgroup = {4, 1, 1}}));
    const std::array<std::uint32_t, 1> zero{0};
    auto counter = take(device.create_buffer<std::uint32_t>(std::span{zero}));
    auto output = device.create_buffer<std::uint32_t>(16);
    CommandEncoder encoder;
    take(encoder.dispatch(pipeline(counter, output), 8u, 4u));
    submit(device, std::move(encoder));
    const auto tickets = take(output.download());
    std::array<bool, 16> seen{};
    for (const auto ticket : tickets) {
        check(ticket < 16 && !seen[ticket], "atomic snapshot reevaluated or lost across a barrier");
        seen[ticket] = true;
    }
    check(take(counter.download_at(0)) == 16, "atomic executed more than once per logical statement");
}

void nested_loop_state(Device &device) {
    Kernel1D kernel = [](BufferWrite<std::uint32_t> out) {
        ThreadgroupArray<std::uint32_t, 4> shared;
        const auto lane = thread_id().x;
        Var<std::uint32_t> value = lane;
        for_(threadgroup_id().x + 1u, [&](UInt outer) {
            for_(outer + 2u, [&](UInt inner) {
                shared.write(lane, value.load());
                threadgroup_barrier();
                value.store(shared.read((lane + 1u) % 4u) + outer * 10u + inner);
                threadgroup_barrier();
            });
            value.store(value.load() + outer * 100u);
        });
        out.write(dispatch_id().x, value.load());
    };
    for (const bool optimize : {false, true}) {
        auto pipeline = take(device.compile(kernel, {.initial_threadgroup = {4, 1, 1}, .optimize_ir = optimize}));
        auto output = device.create_buffer<std::uint32_t>(16);
        CommandEncoder encoder;
        take(encoder.dispatch(pipeline(output), 16u, 4u));
        submit(device, std::move(encoder));
        const auto actual = take(output.download());
        for (std::uint32_t group = 0; group < 4; ++group) {
            std::array<std::uint32_t, 4> values{0, 1, 2, 3};
            for (std::uint32_t outer = 0; outer < group + 1; ++outer) {
                for (std::uint32_t inner = 0; inner < outer + 2; ++inner) {
                    const auto previous = values;
                    for (std::uint32_t lane = 0; lane < 4; ++lane)
                        values[lane] = previous[(lane + 1) % 4] + outer * 10 + inner;
                }
                for (auto &value : values) value += outer * 100;
            }
            for (std::uint32_t lane = 0; lane < 4; ++lane)
                check(actual[group * 4 + lane] == values[lane],
                      "nested loops lost an outer counter or captured inner bound");
        }
    }
}

void loop_exit_and_reentry(Device &device) {
    Kernel1D kernel = [](Uniform<std::uint32_t> extra, BufferWrite<std::uint32_t> out) {
        ThreadgroupArray<std::uint32_t, 4> shared;
        const auto lane = thread_id().x, group = threadgroup_id().x;
        Var<std::uint32_t> value = dispatch_id().x;
        for_(3u, [&](UInt round) {
            shared.write(lane, value.load());
            threadgroup_barrier();
            value.store(shared.read((lane + 1u) % 4u) + round + 1u);
            threadgroup_barrier();
            if_(round == (group + extra.value()) % 3u, [&] { break_(); });
        });
        out.write(dispatch_id().x, value.load());
    };
    for (const bool optimize : {false, true}) {
        const auto pipeline = take(device.compile(kernel, {.initial_threadgroup = {4, 1, 1}, .optimize_ir = optimize}));
        auto output = device.create_buffer<std::uint32_t>(28);
        for (const auto extra : {0u, 2u, 1u}) {
            auto parameter = device.create_uniform(extra);
            CommandEncoder encoder;
            take(encoder.dispatch(pipeline(parameter, output), 28u, 4u));
            submit(device, std::move(encoder));
            const auto actual = take(output.download());
            for (unsigned i = 0; i < actual.size(); ++i) {
                const auto group = i / 4u, rounds = (group + extra) % 3u + 1u;
                const auto expected = group * 4u + (i % 4u + rounds) % 4u + rounds * (rounds + 1u) / 2u;
                check(actual[i] == expected, "loop exit leaked continuation state into another workgroup or dispatch");
            }
        }
    }
}

void persistent_loop_budget(Device &device, std::string_view backend) {
    if (!(backend.empty() || backend == "--interpreter" || backend == "--cpu")) return;
    Kernel1D kernel = [] {
        for_(2u, [](UInt) {
            for_(600000u, [](UInt) {});
            threadgroup_barrier();
        });
    };
    auto pipeline = take(device.compile(kernel, {.initial_threadgroup = {1, 1, 1}, .optimize_ir = false}));
    CommandEncoder encoder;
    take(encoder.dispatch(pipeline(), 1u, 1u));
    auto completion = take(device.submit(std::move(encoder)));
    const auto result = completion.wait();
    check(!result, "resuming a barrier reset the cumulative lane loop budget");
    check(result.error().describe().find("loop iteration limit") != std::string::npos,
          "loop budget exhaustion did not preserve its failure diagnostic");
}
} // namespace

int main(int argc, char **argv) {
    try {
        auto result = tests::create_device(argc > 1 ? argv[1] : "");
        if (!result) {
            std::cerr << result.error().describe() << '\n';
            return result.error().code == ErrorCode::backend_unavailable ? 77 : 1;
        }
        auto device = std::move(*result);
        boolean_shared_snapshots(device);
        repeated_sync(device);
        uniform_branches_and_exits(device);
        atomic_snapshot(device);
        nested_loop_state(device);
        loop_exit_and_reentry(device);
        persistent_loop_budget(device, argc > 1 ? argv[1] : "");
        std::cout << device.name() << ": nested barrier execution passed\n";
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
