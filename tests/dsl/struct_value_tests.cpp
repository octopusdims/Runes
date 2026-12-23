#include "../common/recording.hpp"
#include "../common/backend_device.hpp"
#ifdef RUNES_TEST_MSL
#include <runes/codegen/msl.hpp>
#endif
#ifdef RUNES_TEST_SPIRV
#include <runes/codegen/spirv.hpp>
#endif
#include <runes/ir/passes/aggregate.hpp>
#include <iostream>
#include <optional>

namespace fixture {
struct Pair {
    std::uint32_t first{2}, second{3};
};
struct State {
    Pair pair;
    runes::float3 normal{1, 2, 3};
    runes::float2x2 matrix{{runes::float2{1, 2}, runes::float2{3, 4}}};
    bool active{true};
    std::array<Pair, 2> history{{{5, 7}, {11, 13}}};
    std::uint32_t indices[2]{17, 19};
};
struct Wide {
    std::uint32_t a, b, c, d, e, f, g, h, i, j, k, l, m, n, o, p, q, r, s, t;
};
struct Collisions {
    std::uint32_t node{1}, builder{2}, get{3}, load{4}, store{5}, value_type{6};
    std::uint32_t _node{7}, _builder{8}, _context{9};
};
} // namespace fixture
RUNES_STRUCT(fixture::Pair, first, second);
RUNES_STRUCT(fixture::State, pair, normal, matrix, active, history, indices);
RUNES_STRUCT(fixture::Wide, a, b, c, d, e, f, g, h, i, j, k, l, m, n, o, p, q, r, s, t);
RUNES_STRUCT(fixture::Collisions, node, builder, get, load, store, value_type, _node, _builder, _context);

using namespace runes;
namespace {
void check(bool ok, const char *message) {
    if (!ok) throw std::runtime_error{message};
}
template <typename T> T require(std::expected<T, Error> result) {
    if (!result) throw std::runtime_error{result.error().describe()};
    return std::move(*result);
}
void require(std::expected<void, Error> result) {
    if (!result) throw std::runtime_error{result.error().describe()};
}

void default_members(Device &device) {
    static_assert(std::is_constructible_v<Value<fixture::Pair>, UInt>);
    static_assert(!std::is_constructible_v<Value<fixture::Pair>, UInt, UInt, UInt>);
    static_assert(!std::is_constructible_v<Value<fixture::Pair>, Float3>);
    Callable<fixture::State(std::uint32_t)> make = [](UInt id) {
        return Value<fixture::State>{Value<fixture::Pair>{id}};
    };
    Kernel1D kernel = [&](BufferWrite<std::uint32_t> out) {
        set_block_size(1);
        const auto id = dispatch_id().x;
        const auto value = make(id);
        Var<fixture::State> state{Value<fixture::Pair>{id + 1u}};
        const auto saved = state.load();
        state.pair.second.store(101u);
        out.write(id * 9u, value.pair.first);
        out.write(id * 9u + 1u, value.pair.second + saved.pair.second);
        out.write(id * 9u + 2u, saved.pair.first);
        out.write(id * 9u + 3u, state.pair.second.load());
        out.write(id * 9u + 4u, cast<std::uint32_t>(dsl::extract<2>(value.normal)));
        out.write(id * 9u + 5u, cast<std::uint32_t>(dsl::extract<1>(dsl::extract<1>(value.matrix))));
        out.write(id * 9u + 6u, cast<std::uint32_t>(value.active));
        out.write(id * 9u + 7u, value.history[1].second);
        out.write(id * 9u + 8u, value.indices[1]);
    };
    if (kernel.build_error()) throw std::runtime_error{kernel.build_error()->describe()};
#ifdef RUNES_TEST_MSL
    require(codegen::compile_msl(runes::tests::executable(kernel)));
#endif
#ifdef RUNES_TEST_SPIRV
    require(codegen::compile_spirv(runes::tests::executable(kernel)));
#endif
    auto output = device.create_buffer<std::uint32_t>(18);
    for (const bool optimize : {false, true}) {
        auto pipeline = require(device.compile(kernel, {.optimize_ir = optimize}));
        CommandEncoder commands;
        require(commands.dispatch(pipeline(output), 2u));
        require(require(device.submit(std::move(commands))).wait());
        check(require(output.download()) ==
                  std::vector<std::uint32_t>{0, 6, 1, 101, 3, 4, 1, 13, 19, 1, 6, 2, 101, 3, 4, 1, 13, 19},
              "omitted record members lost defaults or snapshot semantics");
    }
}

void values_and_calls(Device &device) {
    Callable<fixture::Pair(fixture::Pair, bool)> choose = [](Value<fixture::Pair> value, Bool reverse) {
        if_(reverse, [&] { return_(Value<fixture::Pair>{value.second, value.first}); });
        return_(value);
    };
    Callable<void(fixture::Pair &, std::uint32_t &)> update = [](Var<fixture::Pair> &value, Var<std::uint32_t> &field) {
        const auto saved = value.load();
        field.store(29u);
        value.store(Value<fixture::Pair>{saved.second, saved.first});
    };
    if (choose.build_error()) throw std::runtime_error{choose.build_error()->describe()};
    if (update.build_error()) throw std::runtime_error{update.build_error()->describe()};
    Kernel1D kernel = [&](BufferRead<std::uint32_t> tags, BufferWrite<std::uint32_t> out) {
        Var<fixture::State> state;
        const auto initial = state.load();
        state.pair.first.store(23u);
        state.history[1].second.store(31u);
        state.indices[0].store(37u);
        state.active.store(false);
        out.write(0u, initial.pair.first + initial.history[1].second + initial.indices[0]);
        out.write(1u, state.pair.first.load() + state.history[1].second.load() + state.indices[0].load());
        out.write(2u, cast<std::uint32_t>(initial.active));
        out.write(3u, cast<std::uint32_t>(state.active.load()));
        out.write(4u, cast<std::uint32_t>(dsl::extract<2>(initial.normal)));
        out.write(5u, cast<std::uint32_t>(dsl::extract<1>(dsl::extract<1>(initial.matrix))));
        state.store(initial);
        state.store(state.load());
        const auto changed = choose(state.pair.load(), def(true));
        out.write(6u, changed.first * 10u + changed.second);
        update(state.pair, state.pair.first);
        out.write(7u, state.pair.first.load() * 10u + state.pair.second.load());
        out.write(8u, state.history[1].second.load());
        const auto selected = dispatch(
            tags.read(0u), DispatchCandidates{std::array{4u}}, [&] { return Value<fixture::Pair>{41u, 43u}; },
            dispatch_case(4u, [&] { return changed; }));
        out.write(9u, selected.first + selected.second);
        Var<fixture::Wide> wide;
        wide.t.store(47u);
        auto wide_value = wide.load();
        wide.store(fixture::Wide{});
        out.write(10u, wide_value.t + wide.a.load());
        Value<std::array<fixture::Pair, 2>> array{fixture::Pair{53, 59}, fixture::Pair{61, 67}};
        Var<std::array<fixture::Pair, 2>> local{array};
        local[0].store(local[1].load());
        const std::uint32_t host_array[]{59u, 67u};
        const auto fixed = def(host_array);
        out.write(11u, local[0].first.load() + fixed[0]);
    };
    if (kernel.build_error()) throw std::runtime_error{kernel.build_error()->describe()};
    check(kernel.dump_ast().find("fixture::State") != std::string::npos, "source IR lost its named aggregate type");
    require(ir::validate(runes::tests::executable(kernel)));
    for (const auto &node : runes::tests::executable(kernel).nodes)
        check(!node.type.is_aggregate() && node.kind != ir::NodeKind::aggregate_extract &&
                  node.kind != ir::NodeKind::aggregate_insert,
              "shared lowering left aggregate operations");
#ifdef RUNES_TEST_MSL
    require(codegen::compile_msl(runes::tests::executable(kernel)));
#endif
#ifdef RUNES_TEST_SPIRV
    require(codegen::compile_spirv(runes::tests::executable(kernel)));
#endif
    auto tags = device.create_buffer<std::uint32_t>(1);
    auto output = device.create_buffer<std::uint32_t>(12);
    for (bool optimize : {false, true}) {
        auto pipeline = require(device.compile(kernel, {.optimize_ir = optimize}));
        for (auto tag : {4u, 999u}) {
            require(tags.upload(std::span{&tag, 1}));
            CommandEncoder commands;
            require(commands.dispatch(pipeline(tags, output), 1u));
            require(require(device.submit(std::move(commands))).wait());
            check(require(output.download()) ==
                      std::vector<std::uint32_t>{32, 91, 1, 0, 3, 4, 32, 32, 13, tag == 4 ? 5u : 84u, 47, 120},
                  "aggregate value, reference, snapshot, or dispatch result differs");
        }
    }
}

void colliding_field_names(Device &device) {
    using C = fixture::Collisions;
    Callable<C(C)> identity = [](Value<C> value) { return value; };
    Callable<void(C &, std::uint32_t &)> update = [](Var<C> &value, Var<std::uint32_t> &alias) {
        const auto saved = value.load();
        alias.store(99u);
        value.store(saved);
        field<&C::node>(value).store(field<&C::builder>(saved) + 10u);
    };
    Kernel1D kernel = [&](BufferWrite<std::uint32_t> out) {
        Var<C> value;
        const auto saved = identity(value.load());
        auto alias = field<&C::node>(value);
        update(value, alias);
        out.write(0u, field<&C::node>(saved));
        out.write(1u, field<&C::node>(value).load());
        out.write(2u, field<&C::get>(saved) + field<&C::load>(saved) + field<&C::store>(saved));
        out.write(3u, field<&C::value_type>(saved) + field<&C::_node>(saved) + field<&C::_builder>(saved) +
                          field<&C::_context>(saved));
    };
    auto output = device.create_buffer<std::uint32_t>(4);
    for (const bool optimize : {false, true}) {
        auto pipeline = require(device.compile(kernel, {.optimize_ir = optimize}));
        CommandEncoder commands;
        require(commands.dispatch(pipeline(output), 1u));
        require(require(device.submit(std::move(commands))).wait());
        check(require(output.download()) == std::vector<std::uint32_t>{1, 12, 12, 30},
              "field name collision changed value, reference, or snapshot semantics");
    }
    std::optional<Value<C>> escaped;
    Kernel1D first = [&] { escaped.emplace(C{}); };
    check(!first.build_error(), "colliding field names failed to record");
    Kernel1D expired = [&] { (void)field<&C::node>(*escaped); };
    check(expired.build_error().has_value(), "member-pointer access escaped its recording context");
}

void lifetime_and_validation() {
    std::optional<Value<fixture::State>> escaped;
    Kernel1D first = [&] {
        Var<fixture::State> state;
        const auto &builder = state.builder();
        const auto count = builder.function().nodes.size();
        Var<fixture::State> moved{std::move(state)};
        check(builder.function().nodes.size() == count, "moving aggregate state recorded IR");
        bool rejected = false;
        try {
            (void)state.history[0].first.load();
        } catch (const std::exception &) {
            rejected = true;
        }
        check(rejected, "moved-from named field retained a mutable alias");
        escaped.emplace(moved.load());
    };
    check(!first.build_error(), "aggregate lifecycle recording failed");
    Kernel1D invalid_context = [&] { (void)escaped->pair.first.node(); };
    check(invalid_context.build_error().has_value(), "named field escaped its recording context");
    Kernel1D invalid_index = [] {
        Value<fixture::State> value;
        (void)value.history[2];
    };
    check(invalid_index.build_error().has_value(), "fixed-array out-of-bounds field was accepted");
    Kernel1D source = [](BufferWrite<std::uint32_t> out) {
        Value<fixture::Pair> value;
        out.write(0u, value.first);
    };
#ifdef RUNES_TEST_MSL
    require(codegen::compile_msl(runes::tests::ir_fixture(source.ast_function())));
#endif
#ifdef RUNES_TEST_SPIRV
    require(codegen::compile_spirv(runes::tests::ir_fixture(source.ast_function())));
#endif
    auto bad = std::make_shared<ir::Function>(runes::tests::ir_fixture(source.ast_function()));
    const auto flat = ir::lower_aggregates(bad);
    const auto prepared = require(ir::prepare_function(bad, {.enabled = false}));
    check(prepared.diagnostics.optimization_passes.size() == 1, "mandatory aggregate lowering not reported");
    const auto &lowering = prepared.diagnostics.optimization_passes.front();
    check(lowering.name == "aggregate-lowering" && lowering.changed &&
              lowering.exit_reason == ir::PassExitReason::changed && lowering.elapsed_ms >= 0 &&
              lowering.before.nodes == bad->nodes.size() && lowering.after.nodes == flat->nodes.size() &&
              lowering.node_delta == static_cast<std::ptrdiff_t>(flat->nodes.size()) -
                                         static_cast<std::ptrdiff_t>(bad->nodes.size()) &&
              ir::stable_hash(*prepared.function) == ir::stable_hash(*flat),
          "aggregate lowering measurement or result differs");
    for (auto &node : bad->nodes)
        if (node.kind == ir::NodeKind::aggregate_extract) {
            node.index = 99;
            break;
        }
    check(!ir::validate(*bad), "malformed aggregate projection was accepted");
    auto before = ir::stable_hash(runes::tests::ir_fixture(source.ast_function()));
    bad = std::make_shared<ir::Function>(runes::tests::ir_fixture(source.ast_function()));
    for (auto &node : bad->nodes)
        if (node.kind == ir::NodeKind::aggregate_extract) {
            node.index = 1;
            break;
        }
    check(before != ir::stable_hash(*bad), "field identity was omitted from the structural hash");
    auto unreachable = std::make_shared<ir::Function>(runes::tests::ir_fixture(source.ast_function()));
    unreachable->blocks.push_back(
        {.id = static_cast<ir::BlockId>(unreachable->blocks.size()),
         .statements = {{.kind = ir::StatementKind::assign_local,
                         .operands = {ir::invalid_node, ir::invalid_node, ir::invalid_node, ir::invalid_node}}}});
    require(ir::validate(*unreachable));
    require(ir::validate(*ir::lower_aggregates(unreachable)));
    auto empty = std::make_shared<ir::Function>(runes::tests::ir_fixture(source.ast_function()));
    const auto id = static_cast<ir::NodeId>(empty->nodes.size());
    empty->nodes.push_back({.id = id, .kind = ir::NodeKind::constant, .type = runes::type_of<std::tuple<>>()});
    empty->blocks[empty->entry_block].statements.push_back(
        {.kind = ir::StatementKind::expression,
         .operands = {id, ir::invalid_node, ir::invalid_node, ir::invalid_node}});
    require(ir::validate(*empty));
    require(ir::validate(*ir::lower_aggregates(empty)));
}

// Raw IR exercises simultaneous assignment without relying on frontend load()
// to have snapshotted the source leaves already.
void overlapping_assignment(Device &device) {
    Kernel1D kernel = [](BufferWrite<std::uint32_t> out) {
        Var<fixture::Pair> state{fixture::Pair{71, 73}};
        auto &b = state.builder();
        auto value = b.literal(runes::type_of<fixture::Pair>(), {}, {});
        value = b.insert_field(value, 0, state.second.node());
        value = b.insert_field(value, 1, state.first.node());
        b.assign(state.node(), value, {});
        out.write(0u, state.first.load());
        out.write(1u, state.second.load());
    };
    auto output = device.create_buffer<std::uint32_t>(2);
    for (bool optimize : {false, true}) {
        auto pipeline = require(device.compile(kernel, {.optimize_ir = optimize}));
        CommandEncoder commands;
        require(commands.dispatch(pipeline(output), 1u));
        require(require(device.submit(std::move(commands))).wait());
        check(require(output.download()) == std::vector<std::uint32_t>{73, 71},
              "whole assignment overwrote an overlapping source before reading it");
    }
}

void aggregate_uniformity(Device &device) {
    Callable<void(fixture::Pair &)> synchronize = [](Var<fixture::Pair> &state) {
        if_(state.first.load() == 0u, [&] { threadgroup_barrier(); });
        state.second.store(state.second.load() + 7u);
    };
    Kernel1D kernel = [&](BufferWrite<std::uint32_t> out) {
        set_block_size(4);
        Var<fixture::Pair> state{Value<fixture::Pair>{threadgroup_id().x, thread_id().x}};
        synchronize(state);
        out.write(dispatch_id().x, state.second.load());
    };
    check(!kernel.build_error(), "uniform aggregate field was rejected before call expansion");
    auto output = device.create_buffer<std::uint32_t>(8);
    for (const bool optimize : {false, true}) {
        auto pipeline = require(device.compile(kernel, {.optimize_ir = optimize}));
        CommandEncoder commands;
        require(commands.dispatch(pipeline(output), 8u));
        require(require(device.submit(std::move(commands))).wait());
        check(require(output.download()) == std::vector<std::uint32_t>{7, 8, 9, 10, 7, 8, 9, 10},
              "aggregate state was not preserved across synchronization");
    }
    Kernel1D raw = [] {
        Var<fixture::Pair> state{Value<fixture::Pair>{threadgroup_id().x, thread_id().x}};
        if_(state.first.load() == 0u, [&] { threadgroup_barrier(); });
    };
    check(!raw.build_error(), "uniform aggregate field was rejected");
    require(ir::validate(runes::tests::ir_fixture(raw.ast_function())));
    Kernel1D divergent = [] {
        Var<fixture::Pair> state{Value<fixture::Pair>{threadgroup_id().x, thread_id().x}};
        if_(state.second.load() == 0u, [&] { threadgroup_barrier(); });
    };
    check(divergent.build_error() && divergent.build_error()->code == ErrorCode::divergent_barrier,
          "divergent aggregate field was accepted by synchronization validation");
    Callable<void(fixture::Pair &, std::uint32_t &)> alias = [](Var<fixture::Pair> &state, Var<std::uint32_t> &field) {
        state.first.store(0u);
        field.store(thread_id().x);
    };
    Kernel1D divergent_alias = [&] {
        Var<fixture::Pair> state;
        alias(state, state.first);
        if_(state.first.load() == 0u, [&] { threadgroup_barrier(); });
    };
    check(divergent_alias.build_error() && divergent_alias.build_error()->code == ErrorCode::divergent_barrier,
          "aliased aggregate reference hid divergence from synchronization validation");
}
} // namespace

int main(int argc, char **argv) {
    try {
        auto device = tests::create_device(argc > 1 ? argv[1] : "");
        if (!device) {
            std::cerr << device.error().describe() << '\n';
            return device.error().code == ErrorCode::backend_unavailable ? 77 : 1;
        }
        lifetime_and_validation();
        default_members(*device);
        values_and_calls(*device);
        colliding_field_names(*device);
        overlapping_assignment(*device);
        aggregate_uniformity(*device);
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
