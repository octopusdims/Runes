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
    ir::NodeId binary(BinaryOp op, ir::NodeId a, ir::NodeId b) {
        return node({.kind = ir::NodeKind::binary,
                     .type = f.node(a).type,
                     .operands = {a, b, ir::invalid_node, ir::invalid_node},
                     .binary = op});
    }
    ir::NodeId plus(ir::NodeId a, unsigned b = 1) { return binary(BinaryOp::add, a, word(b)); }
    ir::NodeId nonzero(ir::NodeId a) {
        auto id = binary(BinaryOp::not_equal, a, word(0));
        f.node(id).type = type_of<bool>();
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
    ir::detail::PassContext context{*result, statistics, {.max_growth_percent = 100}};
    const auto pass = ir::detail::reuse_expressions(context);
    check(!pass.budget_exhausted && statistics.regional_expressions_reused >= minimum,
          "region expressions were not reused");
    require(ir::validate(*result));
    return result;
}
std::expected<std::vector<unsigned>, Error> execute(Device &device, std::shared_ptr<const ir::Function> function,
                                                    unsigned flag, CompileOptions options = {.optimize_ir = false}) {
    auto input = require(device.create_buffer<unsigned>(std::array{flag, 9u, 0x80000000u, 0x7fc01234u}));
    auto output = require(device.create_buffer<unsigned>(std::array{777u, 777u, 777u, 777u}));
    auto pipeline = require(device.implementation()->compile(std::move(function), options));
    rhi::CommandList commands;
    commands.commands.push_back(
        rhi::DispatchCommand{pipeline, {input.binding(), output.binding()}, {1, 1, 1}});
    auto stream = require(device.implementation()->default_stream());
    auto status = require(rhi::submit_commands(device.implementation(), stream, std::move(commands)))->wait();
    if (!status) return std::unexpected(status.error());
    return output.download();
}

void compare(Device &device, const Fixture &x, std::size_t minimum, unsigned input) {
    auto optimized = optimize(x.f, minimum);
    check(require(execute(device, optimized, input)) ==
              require(execute(device, std::make_shared<ir::Function>(x.f), input)),
          "expression reuse changed execution");
}
void dominance_and_writes(Device &device) {
    Fixture x;
    auto value = x.local(x.input(0));
    x.output(0, x.plus(value));
    auto yes = x.block(), no = x.block();
    x.output(1, x.plus(value), yes);
    x.output(1, x.plus(value), no);
    x.statement({.kind = ir::StatementKind::if_,
                 .operands = {x.nonzero(value), ir::invalid_node, ir::invalid_node, ir::invalid_node},
                 .body = yes,
                 .else_body = no});
    x.assign(value, x.plus(value));
    x.output(2, x.plus(value));
    x.output(3, x.plus(value));
    auto optimized = optimize(x.f, 3);
    check(optimized->block(yes).statements.size() == 1 && optimized->block(no).statements.size() == 1,
          "dominating expression was not shared with both branches");
    for (auto flag : {0u, 1u, 9u}) compare(device, x, 3, flag);

    Fixture joins;
    value = joins.local(joins.input(0));
    yes = joins.block();
    no = joins.block();
    joins.output(0, joins.plus(value), yes);
    joins.output(1, joins.plus(value), yes);
    joins.assign(value, joins.word(50), no);
    joins.statement({.kind = ir::StatementKind::if_,
                     .operands = {joins.nonzero(value), ir::invalid_node, ir::invalid_node, ir::invalid_node},
                     .body = yes,
                     .else_body = no});
    joins.output(2, joins.plus(value));
    joins.output(3, joins.plus(value));
    for (auto flag : {0u, 1u}) compare(device, joins, 2, flag);
    optimized = optimize(joins.f, 2);
    check(optimized->block(yes).statements.front().kind == ir::StatementKind::declare_local,
          "branch-local expression escaped its region");

    Fixture invalidation;
    value = invalidation.local(invalidation.input(0));
    invalidation.output(0, invalidation.plus(value));
    yes = invalidation.block();
    invalidation.assign(value, invalidation.word(50), yes);
    invalidation.statement(
        {.kind = ir::StatementKind::if_,
         .operands = {invalidation.nonzero(value), ir::invalid_node, ir::invalid_node, ir::invalid_node},
         .body = yes});
    invalidation.output(1, invalidation.plus(value));
    invalidation.output(2, invalidation.plus(value));
    for (auto flag : {0u, 1u}) compare(device, invalidation, 1, flag);

    CompilationDiagnostics off, on;
    (void)require(execute(device, std::make_shared<ir::Function>(x.f), 1, {.diagnostics = &off}));
    (void)require(execute(device, std::make_shared<ir::Function>(x.f), 1,
                          {.reuse_region_expressions = true, .diagnostics = &on}));
    auto contains = [](const auto &d) {
        return std::any_of(d.preparation.optimization_passes.begin(), d.preparation.optimization_passes.end(),
                           [](const auto &p) { return p.name == "region-expression-reuse"; });
    };
    check(!contains(off) && contains(on), "region reuse ignored its explicit policy option");
}
void boundaries(Device &device) {
    Fixture loop;
    auto counter = loop.node({.kind = ir::NodeKind::local, .type = type_of<unsigned>()});
    auto body = loop.block();
    loop.output(0, loop.plus(counter), body);
    loop.output(1, loop.plus(counter), body);
    loop.statement({.kind = ir::StatementKind::for_,
                    .operands = {counter, loop.word(0), loop.word(3), loop.word(1)},
                    .body = body});
    compare(device, loop, 1, 0);
    check(require(execute(device, optimize(loop.f, 1), 0))[0] == 3, "loop snapshot did not execute on each iteration");

    Fixture barrier;
    barrier.f.block_size = ThreadgroupSize::one(1);
    auto local = barrier.local(barrier.input(0));
    barrier.output(0, barrier.plus(local));
    auto child = barrier.block();
    barrier.statement({.kind = ir::StatementKind::barrier}, child);
    auto yes = barrier.node({.kind = ir::NodeKind::constant, .type = type_of<bool>(), .immediate = {1}});
    barrier.statement({.kind = ir::StatementKind::if_,
                       .operands = {yes, ir::invalid_node, ir::invalid_node, ir::invalid_node},
                       .body = child});
    barrier.output(1, barrier.plus(local));
    check(ir::stable_hash(*optimize(barrier.f, 0)) == ir::stable_hash(barrier.f),
          "expression availability crossed child synchronization");
    compare(device, barrier, 0, 7);

    Fixture memory;
    // An unsnapshotted memory read must not become a reusable expression even
    // when both reads have the very same node ID.
    auto read = memory.node({.kind = ir::NodeKind::buffer_read,
                             .type = type_of<unsigned>(),
                             .operands = {memory.word(0), ir::invalid_node, ir::invalid_node, ir::invalid_node},
                             .index = 1});
    auto expression = memory.plus(read);
    memory.output(1, expression);
    memory.output(0, memory.word(19));
    memory.output(2, expression);
    check(ir::stable_hash(*optimize(memory.f, 0)) == ir::stable_hash(memory.f),
          "memory-dependent expression was made available across a write");
    compare(device, memory, 0, 0);
    auto result = require(execute(device, optimize(memory.f, 0), 0));
    check(result[1] == 778 && result[2] == 20, "memory snapshot timing changed");
}
void errors() {
    auto device = interpreter::create_device();
    for (unsigned kind = 0; kind < 3; ++kind) {
        Fixture x;
        auto local = x.local(x.input(0));
        auto child = x.block();
        auto bad = kind == 0   ? x.plus(x.input(99))
                   : kind == 1 ? x.binary(BinaryOp::divide, x.word(1), local)
                               : x.node({.kind = ir::NodeKind::cast,
                                         .type = type_of<unsigned>(),
                                         .operands = {x.node({.kind = ir::NodeKind::constant,
                                                              .type = type_of<float>(),
                                                              .immediate = {0x7fc01234u}}),
                                                      ir::invalid_node, ir::invalid_node, ir::invalid_node}});
        x.f.node(bad).location = {.file = "region-error.cpp", .line = kind + 10};
        x.output(0, bad, child);
        x.output(1, bad, child);
        x.statement({.kind = ir::StatementKind::if_,
                     .operands = {x.nonzero(local), ir::invalid_node, ir::invalid_node, ir::invalid_node},
                     .body = child});
        auto optimized = optimize(x.f, 0);
        check(ir::stable_hash(*optimized) == ir::stable_hash(x.f),
              "potentially failing operation was reused or hoisted");
        compare(device, x, 0, 0);
        if (kind == 1) {
            // Invert the predicate to reach integer /0 only in checked builds.
            x.f.node(x.f.block(0).statements.back().operands[0]).binary = BinaryOp::equal;
        }
#ifdef NDEBUG
        if (kind != 0) continue;
#endif
        const auto flag = kind == 1 ? 0u : 1u;
        auto original = execute(device, std::make_shared<ir::Function>(x.f), flag);
        auto actual = execute(device, optimize(x.f, 0), flag);
        check(!original && !actual && original.error().code == actual.error().code &&
                  original.error().message == actual.error().message &&
                  original.error().location.file == actual.error().location.file &&
                  original.error().location.line == actual.error().location.line,
              "reuse changed an observable error");
    }
}
void floating(Device &device) {
    Fixture x;
    auto bits = [&](ir::NodeId id, Type type) {
        return x.node({.kind = ir::NodeKind::bitcast,
                       .type = type,
                       .operands = {id, ir::invalid_node, ir::invalid_node, ir::invalid_node}});
    };
    auto value = x.local(bits(x.input(0), type_of<float>()));
    auto constant = [&](float v) {
        return x.node(
            {.kind = ir::NodeKind::constant, .type = type_of<float>(), .immediate = {std::bit_cast<unsigned>(v)}});
    };
    auto a = constant(-1.0e20f), b = constant(3.0f);
    auto left = [&] { return x.binary(BinaryOp::add, x.binary(BinaryOp::add, value, a), b); };
    auto right = [&] { return x.binary(BinaryOp::add, value, x.binary(BinaryOp::add, a, b)); };
    x.output(0, bits(left(), type_of<unsigned>()));
    x.output(1, bits(left(), type_of<unsigned>()));
    x.output(2, bits(right(), type_of<unsigned>()));
    x.output(3, bits(right(), type_of<unsigned>()));
    for (auto word : {0u, 0x80000000u, 0x7f800000u, 0xff800000u, 0x7fc01234u, std::bit_cast<unsigned>(1.0e20f)})
        compare(device, x, 2, word);
    auto actual = require(execute(device, optimize(x.f, 2), std::bit_cast<unsigned>(1.0e20f)));
    check(actual[0] == std::bit_cast<unsigned>(3.0f) && actual[2] == 0,
          "expression reuse reassociated floating-point arithmetic");
}
void budgets() {
    Fixture x;
    auto local = x.local(x.input(0));
    for (unsigned i = 0; i < 4; ++i) x.output(i, x.plus(local));
    require(ir::validate(x.f));
    for (auto limit : {0u, 8u, 16u, 20u}) {
        auto f = x.f;
        ir::OptimizationStatistics statistics;
        ir::detail::PassContext context{f, statistics, {.max_growth_percent = 100}};
        context.work.remaining = limit;
        const auto result = ir::detail::reuse_expressions(context);
        check(result.budget_exhausted && !result.changed && !statistics.expression_nodes_added &&
                  ir::stable_hash(f) == ir::stable_hash(x.f),
              "incomplete expression analysis committed partial edits");
    }
    for (bool specialization : {false, true}) {
        auto f = x.f;
        ir::OptimizationStatistics statistics;
        ir::detail::PassContext context{
            f,
            statistics,
            {.max_added_nodes = specialization ? 1u : 0u, .max_added_statements = 1u, .max_growth_percent = 100}};
        statistics.specialization_nodes_added = specialization ? 1 : 0;
        const auto result = ir::detail::reuse_expressions(context);
        check(result.budget_exhausted && !result.changed && ir::stable_hash(f) == ir::stable_hash(x.f),
              "expression reuse bypassed the shared growth budget");
    }
    auto f = x.f;
    ir::OptimizationDiagnostics diagnostics;
    ir::detail::PassContext context{
        f, diagnostics.optimizations, {.max_added_nodes = 1, .max_added_statements = 1, .max_growth_percent = 100}};
    ir::detail::PassPipeline pipeline{context, diagnostics};
    const ir::detail::Pass passes[] = {{"reuse", ir::detail::reuse_expressions}};
    require(pipeline.fixed_point(passes, 4));
    check(diagnostics.iterations == 2 && diagnostics.exit_reason == ir::PipelineExitReason::converged &&
              diagnostics.optimizations.expression_nodes_added == 1 &&
              context.remaining_options().max_added_nodes == 0 && context.remaining_options().max_added_statements == 0,
          "expression fixed point renewed its global growth budget");
    require(ir::validate(f));
}
} // namespace
int main(int argc, char **argv) {
    try {
        auto device = tests::create_device(argc > 1 ? argv[1] : "");
        if (!device) {
            std::cerr << device.error().describe() << '\n';
            return device.error().code == ErrorCode::backend_unavailable ? 77 : 1;
        }
        dominance_and_writes(*device);
        boundaries(*device);
        floating(*device);
        errors();
        budgets();
        std::cout << "region expression reuse preserves dominance, snapshots, errors and budgets\n";
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
