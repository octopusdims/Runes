#include "../common/backend_device.hpp"
#include <runes/struct.hpp>
#include <array>
#include <bit>
#include <iostream>
#include <optional>
#include <stdexcept>

using namespace runes;
using namespace runes::dsl;

struct PairData {
    float x{}, y{};
};
RUNES_STRUCT(PairData, x, y);
struct EvaluationData {
    float3 f{};
    float pdf{};
};
RUNES_STRUCT(EvaluationData, f, pdf);
struct EventData {
    EvaluationData evaluation;
    float2x2 frame{};
    unsigned seed{};
};
RUNES_STRUCT(EventData, evaluation, frame, seed);
struct SingleData {
    float value{3.f};
};
RUNES_STRUCT(SingleData, value);
struct IndexData {
    unsigned indices{};
    float from_value{};
    unsigned Fields{};
};
RUNES_STRUCT(IndexData, indices, from_value, Fields);

struct DefaultData {
    float first{2.f};
    PairData pair{7.f, 11.f};
    unsigned tail{13u};
};
RUNES_STRUCT(DefaultData, first, pair, tail);
struct RequiredData {
    float x;
    unsigned tag;
    RequiredData() = delete;
};
RUNES_STRUCT(RequiredData, x, tag);

struct WideData {
    unsigned f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, f16, f17, f18, f19, f20, f21, f22,
        f23, f24, f25, f26, f27, f28, f29, f30, f31;
};
RUNES_STRUCT(WideData, f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, f16, f17, f18, f19, f20,
             f21, f22, f23, f24, f25, f26, f27, f28, f29, f30, f31);
static_assert(std::tuple_size_v<decltype(runes::struct_traits<WideData>::members)> == 32);
static_assert(std::get<0>(runes::struct_traits<WideData>::members).name == "f0");
static_assert(std::get<31>(runes::struct_traits<WideData>::members).name == "f31");
static_assert(std::same_as<decltype(std::declval<Value<WideData>>().f31), Value<unsigned>>);

static_assert(std::is_copy_constructible_v<Value<PairData>> && !std::is_copy_assignable_v<Value<PairData>>);
static_assert(std::is_move_constructible_v<Var<EventData>> && !std::is_copy_constructible_v<Var<EventData>>);

namespace {
void check(bool condition, const char *message) {
    if (!condition) throw std::runtime_error{message};
}
template <typename T> T require(std::expected<T, Error> result) {
    if (!result) throw std::runtime_error{result.error().describe()};
    return std::move(*result);
}
void require(std::expected<void, Error> result) {
    if (!result) throw std::runtime_error{result.error().describe()};
}
void contracts() {
    Callable<EventData(EventData)> identity = [](Value<EventData> value) { return value; };
    check(!identity.build_error(), "nested record callable failed recording");
    const auto &graph = identity.recorded_ir();
    check(graph.formals.size() == 1 && graph.formals[0].type == runes::type_of<EventData>() &&
              graph.return_types == std::vector<runes::Type>{runes::type_of<EventData>()},
          "record layout lost a nested field, vector or matrix");
    Callable<Struct<EventData, float>(EventData)> anonymous = [](Value<EventData> value) {
        return make_struct(value, value.evaluation.pdf);
    };
    check(!anonymous.build_error() && anonymous.recorded_ir().return_types ==
                                          std::vector<runes::Type>{runes::type_of<std::tuple<EventData, float>>()},
          "anonymous and named records do not share their flattened layout");
    std::optional<Value<PairData>> escaped;
    Kernel1D owner = [&] { escaped.emplace(1.f, 2.f); };
    Kernel1D foreign = [&](BufferWrite<float> out) { out.write(0u, escaped->x); };
    check(!owner.build_error() && foreign.build_error(), "record leaf escaped its recording context");
    std::optional<Var<PairData>> position;
    Kernel1D first = [&] { position.emplace(PairData{1.f, 2.f}); };
    Kernel1D second = [&] { (void)position->load(); };
    check(!first.build_error() && second.build_error(), "record position crossed recording contexts");
    Kernel1D names = [](BufferWrite<float> out) {
        Var<IndexData> value{IndexData{3u, 5.f, 7u}};
        out.write(value.indices.load(), value.from_value.load() + cast<float>(value.Fields.load()));
    };
    check(!names.build_error(), "implementation helper names hid ordinary record fields");
}
void definition_identity() {
    Kernel1D kernel = [](BufferRead<unsigned> in, BufferWrite<unsigned> out) {
        Var<unsigned> source{in.read(0u)};
        const auto saved = source.load();
        source.store(7u);
        out.write(0u, saved);
    };
    check(!kernel.build_error(), "definition fixture did not record");
    auto function = kernel.ir_function();
    const auto found =
        std::find_if(function.nodes.begin(), function.nodes.end(), [](const auto &node) { return node.immutable; });
    check(found != function.nodes.end() && found->kind == ir::NodeKind::local,
          "Value snapshot lost its explicit definition identity");
    const auto identity = ir::stable_hash(function);
    const auto cache_identity = ir::preparation_cache_hash(function, false, false);
    auto mutable_copy = function;
    mutable_copy.node(found->id).immutable = false;
    require(ir::validate(mutable_copy));
    check(ir::stable_hash(mutable_copy) != identity &&
              ir::preparation_cache_hash(mutable_copy, false, false) != cache_identity,
          "definition identity was omitted from semantic or cache identity");
    const auto prepared = require(ir::prepare_function(std::make_shared<const ir::Function>(function)));
    check(std::any_of(prepared.function->nodes.begin(), prepared.function->nodes.end(),
                      [](const auto &node) { return node.immutable; }),
          "copy or compaction erased a live definition identity");
    auto forged = function;
    forged.blocks[forged.entry_block].statements.push_back(
        {.kind = ir::StatementKind::assign_local, .operands = {found->id, found->id}});
    check(!ir::validate(forged), "raw IR assigned an immutable definition");
    auto uninitialized = function;
    for (auto &block : uninitialized.blocks)
        for (auto &statement : block.statements)
            if (statement.kind == ir::StatementKind::declare_local && statement.operands[0] == found->id)
                statement.operands[1] = ir::invalid_node;
    check(!ir::validate(uninitialized), "raw IR left an immutable definition uninitialized");
    auto expression_marker = function;
    const auto expression = std::find_if(expression_marker.nodes.begin(), expression_marker.nodes.end(),
                                         [](const auto &node) { return node.kind != ir::NodeKind::local; });
    check(expression != expression_marker.nodes.end(), "definition fixture has no expression");
    expression->immutable = true;
    check(!ir::validate(expression_marker), "raw IR put definition identity on an expression");
    Kernel1D loop = [] { for_(2u, [](UInt) {}); };
    auto loop_ir = loop.ir_function();
    for (auto &block : loop_ir.blocks)
        for (auto &statement : block.statements)
            if (statement.kind == ir::StatementKind::for_) loop_ir.node(statement.operands[0]).immutable = true;
    check(!ir::validate(loop_ir), "raw IR used a definition as mutable induction storage");

    Kernel1D assigned = [] {
        const auto value = def(1u) + 2u;
        value.builder().assign(value.node(), def(3u).node(), SourceLocation::current());
    };
    check(assigned.build_error() && assigned.build_error()->message.find("immutable") != std::string::npos,
          "the recording API accepted a write to a value definition");

    Callable<void(unsigned &)> write = [](Var<unsigned> &value) { value.store(9u); };
    Kernel1D references = [write] {
        Var<unsigned> position{0u};
        const auto value = position.load();
        write(position);
        (void)value;
    };
    auto graph = references.recorded_ir();
    const auto snapshot = std::find_if(graph.body->nodes.begin(), graph.body->nodes.end(),
                                       [](const auto &node) { return node.immutable; });
    check(snapshot != graph.body->nodes.end(), "reference fixture has no immutable definition");
    graph.calls.front().arguments.front().node = snapshot->id;
    check(!ir::validate_recorded(graph), "raw calls passed a definition as a mutable reference");

    Callable<void(unsigned &)> unused_reference = [](Var<unsigned> &) {};
    Kernel1D unused = [unused_reference] {
        Var<unsigned> value{0u};
        unused_reference(value);
    };
    auto unused_graph = unused.recorded_ir();
    auto callee = std::make_shared<ir::RecordedFunction>(*unused_graph.calls.front().callee);
    auto body = std::make_shared<ir::Function>(*callee->body);
    body->node(callee->formals.front().node).immutable = true;
    callee->body = body;
    unused_graph.calls.front().callee = callee;
    check(!ir::validate_recorded(unused_graph), "unused mutable reference formal accepted definition identity");
}
void snapshots(Device &device) {
    Kernel1D kernel = [](BufferWrite<float4> out) {
        Var<PairData> pair{PairData{2.f, 7.f}};
        const auto saved = pair.load();
        pair.store(Value<PairData>{pair.y.load(), pair.x.load()});
        const auto exchanged = pair.load();
        pair.x.store(99.f);
        pair.store(saved);
        const auto restored = pair.load();
        Var<SingleData> single;
        const auto before_loop = single.load();
        for_(4u, [&](UInt i) {
            const auto previous = single.load();
            single.value.store(previous.value + cast<float>(i));
        });
        out.write(0u, make_float4(saved.x, saved.y, exchanged.x, exchanged.y));
        out.write(1u, make_float4(restored.x, restored.y, before_loop.value, single.value.load()));
    };
    for (const bool optimize : {false, true}) {
        auto out = device.create_buffer<float4>(2);
        const auto shader = require(device.compile(kernel, {.optimize_ir = optimize}));
        CommandEncoder commands;
        require(commands.dispatch(shader(out), 1u));
        require(require(device.submit(std::move(commands))).wait());
        const auto result = require(out.download());
        check(result[0] == float4{2.f, 7.f, 7.f, 2.f} && result[1] == float4{2.f, 7.f, 3.f, 9.f},
              "whole snapshots, cross-field stores, defaults or loop execution changed");
    }
}
void calls_and_dispatch(Device &device) {
    Callable<PairData(PairData, unsigned &)> swap = [](Value<PairData> value, Var<unsigned> &calls) {
        calls.store(calls.load() + 1u);
        if_(value.x < 0.f, [&] { return_(Value<PairData>{value.y, value.x}); });
        return Value<PairData>{value.y + 1.f, value.x + 2.f};
    };
    check(!swap.build_error(), "record return or primitive reference failed recording");
    Callable<EventData(EventData)> nested = [](Value<EventData> value) {
        Var<EventData> result{value};
        result.evaluation.pdf.store(value.evaluation.pdf + 1.f);
        result.seed.store(value.seed + 1u);
        return result.load();
    };
    Kernel1D kernel = [swap, nested](BufferWrite<float4> out) {
        const auto lane = dispatch_id().x;
        Var<unsigned> calls{0u};
        const auto input = Value<PairData>{cast<float>(lane) - 1.f, 7.f};
        const auto result = dispatch(
            lane, [&] { return swap(input, calls); },
            dispatch_case(1u, [&] { return swap(Value<PairData>{2.f, 5.f}, calls); }));
        const std::array<unsigned, 0> tags{};
        const DispatchCandidates empty{tags};
        const auto fallback = dispatch(
            lane, empty, [] { return Value<PairData>{11.f, 17.f}; },
            dispatch_case(1u, [] { return Value<PairData>{0.f, 0.f}; }));
        const auto event =
            nested(Value<EventData>{Value<EvaluationData>{make_float3(1.f, 2.f, 3.f), 4.f}, def(float2x2{}), 9u});
        out.write(lane * 2u, make_float4(result.x, result.y, cast<float>(calls.load()), fallback.y));
        out.write(lane * 2u + 1u, make_float4(event.evaluation.pdf, cast<float>(event.seed),
                                              extract<2>(event.evaluation.f), extract<0>(extract<0>(event.frame))));
    };
    for (const bool optimize : {false, true}) {
        auto out = device.create_buffer<float4>(6);
        const auto shader = require(device.compile(kernel, {.optimize_ir = optimize}));
        CommandEncoder commands;
        require(commands.dispatch(shader(out), 3u, 1u));
        require(require(device.submit(std::move(commands))).wait());
        const auto result = require(out.download());
        check(result[0] == float4{7.f, -1.f, 1.f, 17.f} && result[2] == float4{6.f, 4.f, 1.f, 17.f} &&
                  result[4] == float4{8.f, 3.f, 1.f, 17.f},
              "record dispatch changed fallback, selection, references or early returns");
        for (unsigned i = 0; i < 3; ++i)
            check(result[i * 2 + 1] == float4{5.f, 10.f, 3.f, 0.f}, "nested callable field value changed");
    }
}
void aliased_call_snapshots(Device &device) {
    Callable<PairData(PairData, PairData &)> advance = [](Value<PairData> before, Var<PairData> &state) {
        state.x.store(before.y + 1.f);
        state.y.store(before.x + 2.f);
        return before;
    };
    Kernel1D kernel = [advance](BufferRead<float> input, BufferWrite<float4> out) {
        const auto lane = dispatch_id().x;
        Var<PairData> state{input.read(lane), 7.f};
        const auto initial = state.load();
        const auto first = advance(state.load(), state);
        const auto second = advance(state.load(), state);
        out.write(lane * 3u, make_float4(first.x, first.y, second.x, second.y));
        for_(3u, [&](UInt round) {
            const auto previous = advance(state.load(), state);
            // A call result is a snapshot even after a second reference write.
            state.x.store(previous.x + cast<float>(round));
            state.y.store(previous.y - cast<float>(round));
        });
        out.write(lane * 3u + 1u, make_float4(initial.x, initial.y, first.x, first.y));
        out.write(lane * 3u + 2u, make_float4(state.x.load(), state.y.load(), second.x, second.y));
    };
    const std::array values{-3.f, 0.f, 11.f};
    const auto input = require(device.create_buffer<float>(values));
    for (const bool optimize : {false, true}) {
        auto output = device.create_buffer<float4>(values.size() * 3);
        const auto shader = require(device.compile(kernel, {.optimize_ir = optimize}));
        CommandEncoder commands;
        require(commands.dispatch(shader(input, output), unsigned(values.size()), 1u));
        require(require(device.submit(std::move(commands))).wait());
        const auto result = require(output.download());
        for (unsigned i = 0; i < values.size(); ++i) {
            check(result[i * 3] == float4{values[i], 7.f, 8.f, values[i] + 2.f},
                  "aliased reference writes changed an earlier call argument or result");
            check(result[i * 3 + 1] == float4{values[i], 7.f, values[i], 7.f},
                  "loop execution overwrote an outer record snapshot");
            check(result[i * 3 + 2] == float4{values[i] + 6.f, 7.f, 8.f, values[i] + 2.f},
                  "a repeated call reused a stale result or observed later reference writes");
        }
    }
}
void field_initialization(Device &device) {
    Kernel1D kernel = [](BufferWrite<float4> out) {
        const Value<DefaultData> value{DefaultData{5.f}};
        Var<DefaultData> position{DefaultData{17.f, PairData{19.f, 23.f}}};
        Var<PairData> pair{29.f, 31.f};
        Var<SingleData> single{37.f};
        const Value<RequiredData> required{41.f, 43u};
        out.write(0u, make_float4(value.first, value.pair.x, value.pair.y, cast<float>(value.tail)));
        const auto saved = position.load();
        out.write(1u, make_float4(saved.first, saved.pair.x, saved.pair.y, cast<float>(saved.tail)));
        out.write(2u, make_float4(pair.x.load(), pair.y.load(), single.value.load(), required.x));
    };
    auto output = device.create_buffer<float4>(3);
    auto shader = require(device.compile(kernel));
    CommandEncoder commands;
    require(commands.dispatch(shader(output), 1u, 1u));
    require(require(device.submit(std::move(commands))).wait());
    const auto actual = require(output.download());
    check(actual == std::vector<float4>{{5.f, 7.f, 11.f, 13.f}, {17.f, 19.f, 23.f, 13.f}, {29.f, 31.f, 37.f, 41.f}},
          "field initialization lost supplied values, host defaults or nested members");
}
void value_bits(Device &device) {
    const std::array<unsigned, 10> words{0u,          0x80000000u, 1u,          0x80000001u, 0x7f800000u,
                                         0xff800000u, 0x7fc12345u, 0xffc23456u, 0x3f333333u, 0xbecccccdu};
    auto input = require(device.create_buffer<unsigned>(words));
    Kernel1D kernel = [](BufferRead<unsigned> input, BufferWrite<uint2> out) {
        const auto i = dispatch_id().x;
        Var<PairData> value{Value<PairData>{bitcast<float>(input.read(i)), bitcast<float>(input.read((i + 1u) % 10u))}};
        const auto saved = value.load();
        value.store(Value<PairData>{saved.y, saved.x});
        out.write(i, make_uint2(bitcast<unsigned>(value.x.load()), bitcast<unsigned>(value.y.load())));
    };
    for (const bool optimize : {false, true}) {
        auto output = device.create_buffer<uint2>(words.size());
        auto shader = require(device.compile(kernel, {.optimize_ir = optimize}));
        CommandEncoder commands;
        require(commands.dispatch(shader(input, output), unsigned(words.size()), 1u));
        require(require(device.submit(std::move(commands))).wait());
        const auto actual = require(output.download());
        for (unsigned i = 0; i < words.size(); ++i)
            check(actual[i] == uint2{words[(i + 1u) % words.size()], words[i]},
                  "record snapshots changed signed zero, subnormal, infinity or NaN payload bits");
    }
}
} // namespace
int main(int argc, char **argv) {
    try {
        contracts();
        definition_identity();
        auto result = tests::create_device(argc > 1 ? argv[1] : "");
        if (!result && result.error().code == ErrorCode::backend_unavailable) return 77;
        auto device = require(std::move(result));
        snapshots(device);
        calls_and_dispatch(device);
        aliased_call_snapshots(device);
        value_bits(device);
        field_initialization(device);
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
