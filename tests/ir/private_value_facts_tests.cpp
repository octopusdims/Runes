#include "ir/dataflow.hpp"
#include "../common/backend_device.hpp"
#include <runes/dsl.hpp>
#include <runes/dsl/tile.hpp>
#include <array>
#include <bit>
#include <iostream>
#include <limits>
#include <stdexcept>

using namespace runes;
namespace {
void check(bool value, const char *message) {
    if (!value) throw std::runtime_error(message);
}
template <class T> T require(std::expected<T, Error> result) {
    if (!result) throw std::runtime_error(result.error().describe());
    return std::move(*result);
}
void require(std::expected<void, Error> result) {
    if (!result) throw std::runtime_error(result.error().describe());
}
struct Fixture {
    ir::Function f;
    Fixture() {
        f.blocks.push_back({.id = 0});
        f.parameters = {
            {"input", runes::ParameterKind::buffer, runes::type_of<std::uint32_t>(), runes::ResourceAccess::read},
            {"output", runes::ParameterKind::buffer, runes::type_of<std::uint32_t>(),
             runes::ResourceAccess::read_write}};
    }
    ir::NodeId node(ir::Node n) {
        n.id = static_cast<ir::NodeId>(f.nodes.size());
        f.nodes.push_back(std::move(n));
        return f.nodes.back().id;
    }
    ir::NodeId constant(std::uint32_t word, runes::Type type = runes::type_of<std::uint32_t>()) {
        return node({.kind = ir::NodeKind::constant, .type = type, .immediate = {word, word, word, word}});
    }
    ir::NodeId binary(runes::BinaryOp op, ir::NodeId a, ir::NodeId b, bool boolean = false) {
        return node({.kind = ir::NodeKind::binary,
                     .type = boolean ? runes::type_of<bool>() : f.node(a).type,
                     .operands = {a, b, ir::invalid_node, ir::invalid_node},
                     .binary = op});
    }
    ir::BlockId block() {
        auto id = static_cast<ir::BlockId>(f.blocks.size());
        f.blocks.push_back({.id = id});
        return id;
    }
    void statement(ir::Statement s, ir::BlockId b = 0) { f.block(b).statements.push_back(s); }
    ir::NodeId local(ir::NodeId source, ir::BlockId b = 0) {
        auto id = node({.kind = ir::NodeKind::local, .type = f.node(source).type});
        statement(
            {.kind = ir::StatementKind::declare_local, .operands = {id, source, ir::invalid_node, ir::invalid_node}},
            b);
        return id;
    }
    ir::NodeId input(unsigned i, ir::BlockId b = 0) {
        return local(node({.kind = ir::NodeKind::buffer_read,
                           .type = runes::type_of<std::uint32_t>(),
                           .operands = {constant(i), ir::invalid_node, ir::invalid_node, ir::invalid_node},
                           .index = 0}),
                     b);
    }
    ir::NodeId read(ir::NodeId index, ir::BlockId b = 0) {
        return local(node({.kind = ir::NodeKind::private_read,
                           .type = f.private_allocations[0].element_type,
                           .operands = {index, ir::invalid_node, ir::invalid_node, ir::invalid_node},
                           .index = 0}),
                     b);
    }
    void write(ir::NodeId index, ir::NodeId value, ir::BlockId b = 0) {
        statement({.kind = ir::StatementKind::private_write,
                   .operands = {index, value, ir::invalid_node, ir::invalid_node},
                   .index = 0},
                  b);
    }
    ir::NodeId word(ir::NodeId value, unsigned lane = 0) {
        auto type = f.node(value).type;
        if (type.is_vector())
            value = node({.kind = ir::NodeKind::extract,
                          .type = {type.scalar, 1, 1},
                          .operands = {value, ir::invalid_node, ir::invalid_node, ir::invalid_node},
                          .index = lane});
        if (type.scalar == runes::ScalarKind::u32) return value;
        return node({.kind = type.scalar == runes::ScalarKind::bool_ ? ir::NodeKind::cast : ir::NodeKind::bitcast,
                     .type = runes::type_of<std::uint32_t>(),
                     .operands = {value, ir::invalid_node, ir::invalid_node, ir::invalid_node}});
    }
    void output(unsigned i, ir::NodeId value, ir::BlockId b = 0) {
        statement({.kind = ir::StatementKind::buffer_write,
                   .operands = {constant(i), value, ir::invalid_node, ir::invalid_node},
                   .index = 1},
                  b);
    }
    void choice(ir::NodeId value, unsigned i = 0) {
        auto yes = block(), no = block();
        output(i, constant(17), yes);
        output(i, constant(99), no);
        statement({.kind = ir::StatementKind::if_,
                   .operands = {binary(runes::BinaryOp::equal, word(value), constant(0), true), ir::invalid_node,
                                ir::invalid_node, ir::invalid_node},
                   .body = yes,
                   .else_body = no});
    }
};
std::vector<std::uint32_t> execute(Device &device, std::shared_ptr<const ir::Function> function,
                                   const std::array<std::uint32_t, 4> &input, bool fault = false) {
    const std::array initial{777u, 777u, 777u, 777u, 777u, 777u, 777u, 777u};
    auto in = require(device.create_buffer<std::uint32_t>(input));
    auto out = require(device.create_buffer<std::uint32_t>(initial));
    auto pipeline = require(device.implementation()->compile(std::move(function), {.optimize_ir = false}));
    detail::CommandList commands;
    commands.commands.push_back(detail::DispatchCommand{pipeline, {in.binding(), out.binding()}, {1, 1, 1}, {1, 1, 1}});
    auto stream = require(device.implementation()->default_stream());
    auto status = require(detail::submit_commands(device.implementation(), stream, std::move(commands)))->wait();
    if (fault)
        check(!status && status.error().code == ErrorCode::out_of_bounds, "private access no longer faults");
    else
        require(status);
    return require(out.download());
}
unsigned private_reads(const ir::Function &f) {
    return std::count_if(f.nodes.begin(), f.nodes.end(),
                         [](const auto &n) { return n.kind == ir::NodeKind::private_read; });
}
unsigned branches(const ir::Function &f) {
    unsigned count = 0;
    for (const auto &b : f.blocks)
        for (const auto &s : b.statements) count += s.kind == ir::StatementKind::if_;
    return count;
}
Fixture zero_fixture(runes::Type type, bool writes) {
    Fixture x;
    x.f.private_allocations.push_back({type, 4, "zeros"});
    auto index = x.input(0), flag = x.input(1), limit = x.input(2), zero = x.constant(0, type);
    if (writes) {
        auto arm = x.block();
        x.write(index, zero, arm);
        x.statement({.kind = ir::StatementKind::if_,
                     .operands = {x.binary(runes::BinaryOp::not_equal, flag, x.constant(0), true), ir::invalid_node,
                                  ir::invalid_node, ir::invalid_node},
                     .body = arm});
        auto body = x.block(),
             induction = x.node({.kind = ir::NodeKind::local, .type = runes::type_of<std::uint32_t>()});
        auto slot = x.binary(runes::BinaryOp::modulo, x.binary(runes::BinaryOp::add, induction, index), x.constant(4));
        x.write(slot, zero, body);
        x.statement({.kind = ir::StatementKind::for_,
                     .operands = {induction, x.constant(0), limit, x.constant(1)},
                     .body = body});
    }
    auto saved = x.read(index);
    x.choice(saved);
    for (unsigned lane = 0; lane < type.lanes; ++lane) x.output(1 + lane, x.word(saved, lane));
    return x;
}
void zeros(Device &device) {
    unsigned cases = 0;
    for (auto scalar : {runes::ScalarKind::u32, runes::ScalarKind::i32, runes::ScalarKind::bool_})
        for (unsigned lanes : {1u, 3u, 4u})
            for (bool writes : {false, true}) {
                auto x = zero_fixture({scalar, static_cast<std::uint8_t>(lanes), 1}, writes);
                require(ir::validate(x.f));
                auto raw = std::make_shared<ir::Function>(x.f);
                auto prepared = require(ir::prepare_function(raw));
                check(private_reads(*prepared.function) >= 1, "dynamic zero read lost its failure anchor");
                check(branches(*prepared.function) == unsigned(writes), "zero-value predicate did not fold");
                for (auto input : {std::array{0u, 0u, 0u, 99u}, std::array{3u, 1u, 7u, 99u}}) {
                    auto a = execute(device, raw, input), b = execute(device, prepared.function, input);
                    check(a == b && b[0] == 17, "zero array output differs");
                    for (unsigned lane = 0; lane < lanes; ++lane) check(b[1 + lane] == 0, "zero vector lane differs");
                }
                // Same-prepare full retention must remain authoritative.
                auto retained = x.f;
                ir::OptimizationStatistics stats;
                ir::OptimizationOptions options;
                ir::detail::StructuredDataflow flow(retained, stats, options, true);
                (void)flow.run();
                check(branches(retained) == branches(x.f) && private_reads(retained) >= 1,
                      "uniform facts bypassed forced runtime retention");
                ++cases;
            }
    std::cout << "zero_cases=" << cases << " scalar/signed/bool/vector dynamic access, loop and retain passed\n";
}
void reject_and_snapshots(Device &device) {
    for (unsigned mode = 0; mode < 5; ++mode) {
        Fixture x;
        x.f.private_allocations.push_back({runes::type_of<std::uint32_t>(), 4, "reject"});
        auto index = x.input(0), flag = x.input(1), unknown = x.input(3);
        auto saved = x.read(index);
        x.output(0, saved);
        if (mode == 0) x.write(index, x.constant(9));
        if (mode == 1) x.write(index, unknown);
        if (mode == 2) {
            auto arm = x.block();
            x.write(index, x.constant(9), arm);
            x.statement({.kind = ir::StatementKind::if_,
                         .operands = {x.binary(runes::BinaryOp::not_equal, flag, x.constant(0), true), ir::invalid_node,
                                      ir::invalid_node, ir::invalid_node},
                         .body = arm});
        }
        if (mode == 3) {
            x.write(index, unknown);
            auto middle = x.read(index);
            x.output(2, middle);
            x.write(index, x.constant(0));
        }
        if (mode == 4) {
            auto body = x.block(),
                 induction = x.node({.kind = ir::NodeKind::local, .type = runes::type_of<std::uint32_t>()});
            x.write(index, unknown, body);
            x.statement({.kind = ir::StatementKind::for_,
                         .operands = {induction, x.constant(0), flag, x.constant(1)},
                         .body = body});
        }
        auto after = x.read(index);
        x.output(1, after);
        x.output(3, saved);
        x.choice(after, 4);
        auto raw = std::make_shared<ir::Function>(x.f);
        auto prepared = require(ir::prepare_function(raw));
        for (unsigned flag_word : {0u, 1u}) {
            std::array input{2u, flag_word, 0u, 13u};
            auto a = execute(device, raw, input), b = execute(device, prepared.function, input);
            unsigned expected = mode == 0   ? 9
                                : mode == 1 ? 13
                                : mode == 2 ? (flag_word ? 9 : 0)
                                : mode == 4 ? (flag_word ? 13 : 0)
                                            : 0;
            check(a == b && b[0] == 0 && b[1] == expected && b[3] == 0 && b[4] == (expected ? 99u : 17u),
                  "unknown/nonzero/conditional store or old snapshot was misclassified");
            if (mode == 3) check(b[2] == 13, "later zero store restored an invalid global fact");
        }
    }
    std::cout << "reject_cases=5 unknown/nonzero/conditional/late-zero/loop and snapshots passed\n";
}
void faults() {
    auto device = interpreter::create_device();
    for (bool write : {false, true}) {
        Fixture x;
        x.f.private_allocations.push_back({runes::type_of<std::uint32_t>(), 4, "fault"});
        auto index = x.input(0);
        x.output(0, x.constant(7));
        if (write)
            x.write(index, x.constant(0));
        else
            (void)x.read(index);
        x.output(1, x.constant(17));
        auto raw = std::make_shared<ir::Function>(x.f);
        auto prepared = require(ir::prepare_function(raw));
        auto a = execute(device, raw, {4u, 0u, 0u, 0u}, true),
             b = execute(device, prepared.function, {4u, 0u, 0u, 0u}, true);
        check(a == b && b[0] == 7 && b[1] == 777, "private OOB reordered preceding/following effects");
    }
    std::cout << "fault_cases=2 Interpreter read/write failure order passed (no GPU OOB dispatch)\n";
}
void exits(Device &device) {
    for (auto exit : {ir::StatementKind::break_, ir::StatementKind::continue_, ir::StatementKind::return_}) {
        Fixture x;
        x.f.private_allocations.push_back({runes::type_of<std::uint32_t>(), 4, "exit"});
        auto index = x.input(0), count = x.local(x.constant(0)), body = x.block(), arm = x.block();
        auto induction = x.node({.kind = ir::NodeKind::local, .type = runes::type_of<std::uint32_t>()});
        x.output(0, x.constant(31));
        x.write(index, x.constant(0), body);
        x.statement({.kind = ir::StatementKind::assign_local,
                     .operands = {count, x.binary(runes::BinaryOp::add, count, x.constant(1)), ir::invalid_node,
                                  ir::invalid_node}},
                    body);
        auto saved = x.read(index, body);
        x.statement({.kind = exit}, arm);
        x.output(0, x.constant(999), arm);
        x.statement({.kind = ir::StatementKind::if_,
                     .operands = {x.binary(runes::BinaryOp::equal, saved, x.constant(0), true), ir::invalid_node,
                                  ir::invalid_node, ir::invalid_node},
                     .body = arm},
                    body);
        x.output(0, x.constant(888), body);
        x.statement({.kind = ir::StatementKind::for_,
                     .operands = {induction, x.constant(0), x.input(2), x.constant(1)},
                     .body = body});
        x.output(0, count);
        auto raw = std::make_shared<ir::Function>(x.f);
        auto prepared = require(ir::prepare_function(raw));
        auto a = execute(device, raw, {2u, 0u, 3u, 0u}), b = execute(device, prepared.function, {2u, 0u, 3u, 0u});
        check(a == b && b[0] == (exit == ir::StatementKind::break_      ? 1u
                                 : exit == ir::StatementKind::continue_ ? 3u
                                                                        : 31u),
              "known-zero selected exit changed control/effect order");
    }
    std::cout << "exit_cases=3 break/continue/return passed\n";
}
void float_paths(Device &device) {
    const std::array dynamic_values{1.f, std::numeric_limits<float>::infinity(),
                                    -std::numeric_limits<float>::infinity()};
    auto values = require(device.create_buffer<float>(dynamic_values));
    for (unsigned mode = 0; mode < 4; ++mode) {
        Kernel1D kernel = [mode](BufferRead<float> input, BufferWrite<std::uint32_t> output) {
            PrivateArray<std::uint32_t> zero(4u);
            const auto lane = dispatch_id().x;
            const auto v = zero.read(lane % 4u);
            if (mode == 0) {
                const auto f = cast<float>(v) + 0x1p-126f;
                output.write(lane, bitcast<std::uint32_t>((f * .5f) * 0x1p126f));
            } else if (mode == 1) {
                Var<float> f;
                if_else(v == 0u, [&] { f.store(0x1p-126f); }, [&] { f.store(input.read(lane)); });
                output.write(lane, bitcast<std::uint32_t>((f.load() * .5f) * 0x1p126f));
            } else if (mode == 2) {
                const auto f = bitcast<float>(v);
                output.write(lane, bitcast<std::uint32_t>(runes::exp(f * input.read(lane))));
            } else {
                const auto f = bitcast<float>(v + 0x00800000u);
                output.write(lane, bitcast<std::uint32_t>((f * .5f) * 0x1p126f));
            }
        };
        std::array<std::vector<std::uint32_t>, 2> results;
        for (bool optimize : {false, true}) {
            auto output = device.create_buffer<std::uint32_t>(3);
            auto pipeline = require(device.compile(kernel, {.optimize_ir = optimize}));
            CommandEncoder commands;
            require(commands.dispatch(pipeline(values, output), 3u, 1u));
            require(require(device.submit(std::move(commands))).wait());
            results[optimize] = require(output.download());
        }
        std::cout << "float_mode=" << mode << " generic=" << results[0][0] << ',' << results[0][1] << ','
                  << results[0][2] << " optimized=" << results[1][0] << ',' << results[1][1] << ',' << results[1][2]
                  << '\n';
        check(results[0] == results[1], "no-table private integer fact changed floating bit contract");
    }
    // A float allocation must never acquire an integer zero fact, even if its
    // initial value is zero; later writes preserve subnormal payloads.
    Kernel1D bits = [](BufferWrite<std::uint32_t> output) {
        PrivateArray<float> floats(4u);
        const auto i = dispatch_id().x % 4u;
        floats.write(i, bitcast<float>(UInt{1u}));
        output.write(dispatch_id().x, bitcast<std::uint32_t>(floats.read(i)));
    };
    for (bool optimize : {false, true}) {
        auto output = device.create_buffer<std::uint32_t>(3);
        auto pipeline = require(device.compile(bits, {.optimize_ir = optimize}));
        CommandEncoder commands;
        require(commands.dispatch(pipeline(output), 3u, 1u));
        require(require(device.submit(std::move(commands))).wait());
        check(require(output.download()) == std::vector<std::uint32_t>(3, 1u),
              "float private subnormal payload changed");
    }
}
void index_tree_protection(Device &device) {
    Fixture x;
    x.f.private_allocations.push_back({runes::type_of<std::uint32_t>(), 4, "source_zero"});
    x.f.private_allocations.push_back({runes::type_of<std::uint32_t>(), 2, "index_target"});
    auto source = x.read(x.input(0));
    auto as_float = x.node({.kind = ir::NodeKind::bitcast,
                            .type = runes::type_of<float>(),
                            .operands = {x.binary(runes::BinaryOp::add, source, x.constant(0x00800000u)),
                                         ir::invalid_node, ir::invalid_node, ir::invalid_node}});
    auto half = x.binary(runes::BinaryOp::multiply, as_float, x.constant(0x3f000000u, runes::type_of<float>()));
    auto scaled = x.binary(runes::BinaryOp::multiply, half, x.constant(0x7f000000u, runes::type_of<float>()));
    auto index = x.node({.kind = ir::NodeKind::cast,
                         .type = runes::type_of<std::uint32_t>(),
                         .operands = {scaled, ir::invalid_node, ir::invalid_node, ir::invalid_node}});
    // Valid direct IR: no snapshot materializes this outer read or its index.
    // Both possible backend values (0/1) are in bounds; never dispatch GPU OOB.
    auto outer = x.node({.kind = ir::NodeKind::private_read,
                         .type = runes::type_of<std::uint32_t>(),
                         .operands = {index, ir::invalid_node, ir::invalid_node, ir::invalid_node},
                         .index = 1});
    x.output(0, outer);
    require(ir::validate(x.f));
    auto raw = std::make_shared<ir::Function>(x.f);
    auto prepared = require(ir::prepare_function(raw));
    auto a = execute(device, raw, {2u, 0u, 0u, 0u}), b = execute(device, prepared.function, {2u, 0u, 0u, 0u});
    check(a == b && b[0] == 0, "index-tree zero read changed output");
    const auto exposed =
        std::count_if(prepared.function->nodes.begin(), prepared.function->nodes.end(), [](const auto &n) {
            return n.kind == ir::NodeKind::constant && n.type == runes::type_of<float>() &&
                   n.immediate[0] == 0x00800000u;
        });
    std::cout << "index_tree_new_float_min_normal_literals=" << exposed << '\n';
    check(exposed == 0, "private zero result skipped floating consumption in its access index");
}
void unused_array_preflight() {
    Fixture x;
    x.f.private_allocations.push_back({runes::type_of<std::uint32_t>(), 4, "never_read"});
    // This would exhaust the minimum inspection work budget if an unread
    // allocation alone enabled the floating preflight. Writes remain observable.
    const auto zero = x.constant(0), one = x.constant(1);
    for (unsigned i = 0; i < 4500; ++i)
        x.statement({.kind = ir::StatementKind::buffer_write,
                     .operands = {zero, one, ir::invalid_node, ir::invalid_node},
                     .index = 1});
    ir::OptimizationStatistics stats;
    ir::OptimizationOptions options;
    ir::detail::StructuredDataflow flow(x.f, stats, options);
    (void)flow.run();
    check(std::none_of(stats.fallbacks.begin(), stats.fallbacks.end(),
                       [](const auto &fallback) { return fallback.reason.starts_with("floating-exposure"); }),
          "unread zero scratch triggered a needless floating preflight");
    check(x.f.block(0).statements.size() == 4500, "unused scratch fixture lost observable writes");
    std::cout << "unread_array_no_preflight passed\n";
}
void tile_output(Device &device) {
    auto recorded = std::make_shared<ast::Function>();
    recorded->blocks.push_back({.id = 0});
    recorded->parameters = {
        {"a", runes::ParameterKind::buffer, runes::type_of<float>(), runes::ResourceAccess::read},
        {"b", runes::ParameterKind::buffer, runes::type_of<float>(), runes::ResourceAccess::read},
        {"out", runes::ParameterKind::buffer, runes::type_of<float>(), runes::ResourceAccess::write}};
    dsl::detail::RecordingContext builder{recorded};
    tile::Lowering lowering{builder, 32};
    auto mask = lowering.splat(builder.literal(runes::type_of<bool>(), {1, 0, 0, 0}), {});
    auto offsets = lowering.reshape(lowering.arange(0, 1), {1, 1});
    auto zero = builder.literal(runes::type_of<float>(), {});
    auto a = lowering.load(
        offsets, mask, zero, runes::type_of<float>(),
        [&](auto i) { return builder.buffer_read(0, i, runes::type_of<float>(), {}); }, 0, true);
    auto b = lowering.load(
        offsets, mask, zero, runes::type_of<float>(),
        [&](auto i) { return builder.buffer_read(1, i, runes::type_of<float>(), {}); }, 1, true);
    auto result = lowering.local(lowering.dot(a, b));
    lowering.store(offsets, result, mask, [&](auto i, auto v) { builder.buffer_write(2, i, v, {}); }, 2);
    auto function = require(ir::lower_entry(recorded)).function;
    require(ir::validate(*function));
    check(!function->tile_dots.empty(), "tile output fixture omitted the native output allocation");
    auto prepared = require(ir::prepare_function(function));
    auto left = require(device.create_buffer<float>(std::array{2.f}));
    auto right = require(device.create_buffer<float>(std::array{3.f}));
    for (std::shared_ptr<const ir::Function> current :
         {std::shared_ptr<const ir::Function>{function}, prepared.function}) {
        auto output = device.create_buffer<float>(1);
        auto pipeline = require(
            device.implementation()->compile(current, {.initial_threadgroup = {32, 1, 1}, .optimize_ir = false}));
        detail::CommandList commands;
        commands.commands.push_back(detail::DispatchCommand{
            pipeline, {left.binding(), right.binding(), output.binding()}, {32, 1, 1}, {32, 1, 1}});
        auto stream = require(device.implementation()->default_stream());
        require(require(detail::submit_commands(device.implementation(), stream, std::move(commands)))->wait());
        check(require(output.download()) == std::vector<float>{6.f},
              "tile output was mistaken for zero-initialized scratch");
    }
}
} // namespace
int main(int argc, char **argv) {
    try {
        auto device = require(tests::create_device(argc > 1 ? argv[1] : ""));
        zeros(device);
        reject_and_snapshots(device);
        faults();
        exits(device);
        float_paths(device);
        index_tree_protection(device);
        unused_array_preflight();
        tile_output(device);
        std::cout << "uniform private zero semantic contracts passed\n";
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
