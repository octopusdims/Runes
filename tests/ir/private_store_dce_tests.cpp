#include "ir/passes/pass.hpp"
#include "../common/backend_device.hpp"
#include <runes/runtime/kernel.hpp>
#include <array>
#include <bit>
#include <iostream>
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
struct Fixture {
    ir::Function f;
    Fixture() {
        f.blocks.push_back({.id = 0});
        f.parameters = {{"input", ParameterKind::buffer, type_of<unsigned>(), ResourceAccess::read},
                        {"output", ParameterKind::buffer, type_of<unsigned>(), ResourceAccess::read_write}};
        f.private_allocations.push_back({type_of<unsigned>(), 2, "private"});
    }
    ir::NodeId node(ir::Node value) {
        value.id = static_cast<ir::NodeId>(f.nodes.size());
        f.nodes.push_back(value);
        return value.id;
    }
    ir::NodeId word(unsigned value) {
        return node({.kind = ir::NodeKind::constant, .type = type_of<unsigned>(), .immediate = {value}});
    }
    ir::NodeId input(unsigned index) {
        return node({.kind = ir::NodeKind::buffer_read,
                     .type = type_of<unsigned>(),
                     .operands = {word(index), ir::invalid_node, ir::invalid_node, ir::invalid_node}});
    }
    ir::NodeId local(ir::NodeId value) {
        auto id = node({.kind = ir::NodeKind::local, .type = f.node(value).type});
        statement(
            {.kind = ir::StatementKind::declare_local, .operands = {id, value, ir::invalid_node, ir::invalid_node}});
        return id;
    }
    ir::BlockId block() {
        auto id = static_cast<ir::BlockId>(f.blocks.size());
        f.blocks.push_back({.id = id});
        return id;
    }
    void statement(ir::Statement value, ir::BlockId block = 0) { f.block(block).statements.push_back(value); }
    void assign(ir::NodeId local, ir::NodeId value, ir::BlockId block = 0) {
        statement(
            {.kind = ir::StatementKind::assign_local, .operands = {local, value, ir::invalid_node, ir::invalid_node}},
            block);
    }
    void write(unsigned slot, ir::NodeId value, ir::BlockId block = 0) {
        statement({.kind = ir::StatementKind::private_write,
                   .operands = {word(slot), value, ir::invalid_node, ir::invalid_node}},
                  block);
    }
    ir::NodeId read(unsigned slot) {
        return node({.kind = ir::NodeKind::private_read,
                     .type = f.private_allocations[0].element_type,
                     .operands = {word(slot), ir::invalid_node, ir::invalid_node, ir::invalid_node}});
    }
    void output(unsigned slot, ir::NodeId value, ir::BlockId block = 0) {
        statement({.kind = ir::StatementKind::buffer_write,
                   .operands = {word(slot), value, ir::invalid_node, ir::invalid_node},
                   .index = 1},
                  block);
    }
};
std::shared_ptr<ir::Function> optimize(const ir::Function &source, std::size_t minimum) {
    require(ir::validate(source));
    auto result = std::make_shared<ir::Function>(source);
    ir::OptimizationStatistics statistics;
    ir::detail::PassContext context{*result, statistics, {}};
    auto pass = ir::detail::private_store_dce(context);
    check(!pass.budget_exhausted && statistics.private_writes_removed >= minimum,
          "dead private writes were not eliminated");
    require(ir::validate(*result));
    return result;
}
std::expected<std::vector<unsigned>, Error> execute(Device &device, std::shared_ptr<const ir::Function> function,
                                                    unsigned flag, CompileOptions options = {.optimize_ir = false}) {
    auto input = require(device.create_buffer<unsigned>(std::array{flag, 9u, 0x80000000u, 0x7fc01234u}));
    auto output = require(device.create_buffer<unsigned>(std::array{777u, 777u, 777u, 777u}));
    auto pipeline = require(device.implementation()->compile(std::move(function), options));
    detail::CommandList commands;
    commands.commands.push_back(
        detail::DispatchCommand{pipeline, {input.binding(), output.binding()}, {1, 1, 1}, {1, 1, 1}});
    auto stream = require(device.implementation()->default_stream());
    auto status = require(detail::submit_commands(device.implementation(), stream, std::move(commands)))->wait();
    if (!status) return std::unexpected(status.error());
    return output.download();
}
void branches(Device &device) {
    Fixture x;
    auto value = x.local(x.word(0));
    x.write(0, x.word(1));
    x.write(0, x.word(2));
    x.assign(value, x.word(11));
    x.assign(value, x.word(12));
    auto yes = x.block(), no = x.block();
    x.write(0, x.word(3), yes);
    x.assign(value, x.word(13), yes);
    x.write(0, x.word(4), no);
    x.assign(value, x.word(14), no);
    auto condition = x.node({.kind = ir::NodeKind::binary,
                             .type = type_of<bool>(),
                             .operands = {x.input(0), x.word(0), ir::invalid_node, ir::invalid_node},
                             .binary = BinaryOp::not_equal});
    x.statement({.kind = ir::StatementKind::if_,
                 .operands = {condition, ir::invalid_node, ir::invalid_node, ir::invalid_node},
                 .body = yes,
                 .else_body = no});
    x.output(0, x.read(0));
    x.output(1, value);
    auto transformed = optimize(x.f, 4);
    for (auto flag : {0u, 1u}) {
        auto original = require(execute(device, std::make_shared<ir::Function>(x.f), flag));
        auto actual = require(execute(device, transformed, flag));
        check(actual == original && actual[0] == (flag ? 3u : 4u) && actual[1] == (flag ? 13u : 14u),
              "branch join changed private or local values");
    }
    x.f.blocks[no].statements.clear();
    transformed = optimize(x.f, 2);
    auto actual = require(execute(device, transformed, 0));
    check(actual[0] == 2 && actual[1] == 12, "one-arm overwrite incorrectly killed the incoming value");
    // Runtime opt-in must use the same pass and keep the default path disabled.
    CompilationDiagnostics off, on;
    (void)require(execute(device, std::make_shared<ir::Function>(x.f), 0, {.diagnostics = &off}));
    (void)require(execute(device, std::make_shared<ir::Function>(x.f), 0,
                          {.eliminate_dead_private_writes = true, .diagnostics = &on}));
    auto contains = [](const auto &d) {
        return std::any_of(d.preparation.optimization_passes.begin(), d.preparation.optimization_passes.end(),
                           [](const auto &p) { return p.name == "private-store-dce"; });
    };
    check(!contains(off) && contains(on), "private store pass ignored its explicit policy option");
}
void boundaries(Device &device) {
    Fixture x;
    x.write(0, x.word(1));
    x.statement({.kind = ir::StatementKind::barrier});
    x.write(0, x.word(2));
    x.output(0, x.read(0));
    auto transformed = optimize(x.f, 0);
    check(ir::stable_hash(*transformed) == ir::stable_hash(x.f), "dead-write proof crossed a barrier");
    check(require(execute(device, transformed, 0))[0] == 2, "barrier fixture changed execution");

    Fixture dynamic;
    dynamic.write(0, dynamic.word(1));
    dynamic.write(0, dynamic.word(2));
    auto read = dynamic.node({.kind = ir::NodeKind::private_read,
                              .type = type_of<unsigned>(),
                              .operands = {dynamic.input(0), ir::invalid_node, ir::invalid_node, ir::invalid_node}});
    dynamic.output(0, read);
    check(ir::stable_hash(*optimize(dynamic.f, 0)) == ir::stable_hash(dynamic.f),
          "unknown private index acquired an alias proof");

    Fixture loop;
    auto counter = loop.node({.kind = ir::NodeKind::local, .type = type_of<unsigned>()});
    auto body = loop.block();
    loop.write(0, loop.word(0));
    loop.write(1, loop.word(1), body);
    loop.write(1, counter, body);
    loop.output(1, loop.read(1), body);
    loop.statement({.kind = ir::StatementKind::for_,
                    .operands = {counter, loop.word(0), loop.word(3), loop.word(1)},
                    .body = body});
    loop.output(0, loop.read(0));
    transformed = optimize(loop.f, 1);
    check(require(execute(device, transformed, 0)) ==
              require(execute(device, std::make_shared<ir::Function>(loop.f), 0)),
          "dead-write proof crossed a loop backedge");
}
void errors() {
    auto device = interpreter::create_device();
    for (unsigned kind = 0; kind < 3; ++kind) {
        Fixture x;
        auto bad = kind == 0   ? x.input(99)
                   : kind == 1 ? x.node({.kind = ir::NodeKind::binary,
                                         .type = type_of<unsigned>(),
                                         .operands = {x.word(1), x.word(0), ir::invalid_node, ir::invalid_node},
                                         .binary = BinaryOp::divide})
                               : x.node({.kind = ir::NodeKind::cast,
                                         .type = type_of<unsigned>(),
                                         .operands = {x.node({.kind = ir::NodeKind::constant,
                                                              .type = type_of<float>(),
                                                              .immediate = {0x7fc01234u}}),
                                                      ir::invalid_node, ir::invalid_node, ir::invalid_node}});
        x.write(0, bad);
        x.f.node(bad).location = {.file = "private-store-error.cpp", .line = 100u + kind};
        x.write(0, x.word(2));
        x.output(0, x.read(0));
        auto optimized = optimize(x.f, 1);
        check(optimized->block(0).statements.front().kind == ir::StatementKind::expression &&
                  optimized->block(0).statements.front().operands[0] == bad,
              "dead write lost the original failing expression");
#ifdef NDEBUG
        // Numeric-domain diagnostics are part of the checked build contract.
        // Release still must retain the operation, but executing integer /0
        // there is outside the backend's defined arithmetic domain.
        if (kind != 0) continue;
#endif
        auto original = execute(device, std::make_shared<ir::Function>(x.f), 0);
        auto transformed = execute(device, optimized, 0);
        check(!original && !transformed && original.error().code == transformed.error().code &&
                  original.error().message == transformed.error().message &&
                  original.error().location.file == transformed.error().location.file &&
                  original.error().location.line == transformed.error().location.line,
              "dead write suppressed or changed a value-computation error");
        auto prepared = require(ir::prepare_function(
            std::make_shared<ir::Function>(x.f),
            {.eliminate_dead_private_writes = true, .max_added_nodes = 0, .max_added_statements = 0}));
        auto integrated = execute(device, prepared.function, 0);
        check(!integrated && integrated.error().code == original.error().code &&
                  integrated.error().message == original.error().message,
              "pipeline cleanup suppressed a preserved value-computation error");
    }
    Fixture invalid;
    invalid.write(99, invalid.word(1));
    invalid.write(99, invalid.word(2));
    check(ir::stable_hash(*optimize(invalid.f, 0)) == ir::stable_hash(invalid.f), "out-of-bounds store was removed");
}
void anchors_and_float_bits(Device &device) {
    Fixture atomic;
    auto increment = atomic.node({.kind = ir::NodeKind::atomic_fetch_add,
                                  .type = type_of<unsigned>(),
                                  .operands = {atomic.word(3), atomic.word(1), ir::invalid_node, ir::invalid_node},
                                  .index = 1});
    atomic.statement({.kind = ir::StatementKind::expression,
                      .operands = {increment, ir::invalid_node, ir::invalid_node, ir::invalid_node}});
    atomic.write(0, increment);
    atomic.write(0, atomic.word(2));
    atomic.output(0, atomic.read(0));
    auto transformed = optimize(atomic.f, 0);
    check(require(execute(device, transformed, 0))[3] == 778, "dead store duplicated or dropped an atomic anchor");
    Fixture floating;
    floating.f.private_allocations[0].element_type = type_of<float>();
    auto value = floating.node({.kind = ir::NodeKind::bitcast,
                                .type = type_of<float>(),
                                .operands = {floating.input(0), ir::invalid_node, ir::invalid_node, ir::invalid_node}});
    auto local = floating.local(value);
    floating.assign(local, value);
    floating.assign(local, value);
    floating.write(0, value);
    floating.write(0, value);
    auto bits = [&](ir::NodeId id) {
        return floating.node({.kind = ir::NodeKind::bitcast,
                              .type = type_of<unsigned>(),
                              .operands = {id, ir::invalid_node, ir::invalid_node, ir::invalid_node}});
    };
    floating.output(0, bits(local));
    floating.output(1, bits(floating.read(0)));
    transformed = optimize(floating.f, 2);
    for (auto word : {0u, 0x80000000u, 0x7f800000u, 0xff800000u, 0x7fc01234u}) {
        const auto actual = require(execute(device, transformed, word));
        check(actual[0] == word && actual[1] == word, "dead write changed NaN, infinity or signed-zero bits");
    }
}
void budget() {
    Fixture x;
    auto target = x.local(x.word(0));
    auto one = x.word(1);
    for (unsigned i = 0; i < 100; ++i) x.assign(target, one);
    require(ir::validate(x.f));
    for (auto limit : {0u, 10u, 250u, 350u}) {
        auto function = x.f;
        ir::OptimizationStatistics statistics;
        ir::detail::PassContext context{function, statistics, {}};
        context.work.remaining = limit;
        const auto pass = ir::detail::private_store_dce(context);
        check(pass.budget_exhausted && context.work.exhausted && !pass.changed &&
                  ir::stable_hash(function) == ir::stable_hash(x.f) && !statistics.private_writes_removed,
              "incomplete dead-write analysis committed partial edits or reset its budget");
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
        branches(*device);
        boundaries(*device);
        anchors_and_float_bits(*device);
        errors();
        budget();
        std::cout << "private store elimination preserves branch, loop, error and budget contracts\n";
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
