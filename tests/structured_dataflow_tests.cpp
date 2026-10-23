#include "../src/ir/dataflow.hpp"
#include "backend_device.hpp"
#include <runes/dsl.hpp>
#include <runes/codegen/msl.hpp>
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <functional>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string_view>
#include <vector>

using namespace runes;
namespace literal_transfer {
void check(bool ok, const char *message) {
    if (!ok) throw std::runtime_error(message);
}
template <class T> T require(std::expected<T, Error> x) {
    if (!x) throw std::runtime_error(x.error().describe());
    return std::move(*x);
}
void require(std::expected<void, Error> x) {
    if (!x) throw std::runtime_error(x.error().describe());
}
struct Fixture {
    ir::Function f;
    Fixture() { f.blocks.push_back({.id = 0}); }
    ir::NodeId node(ir::Node n) {
        n.id = static_cast<ir::NodeId>(f.nodes.size());
        f.nodes.push_back(std::move(n));
        return f.nodes.back().id;
    }
    ir::NodeId constant(std::uint32_t value) {
        return node({.kind = ir::NodeKind::constant, .type = ir::type_of<std::uint32_t>(), .immediate = {value}});
    }
    ir::NodeId binary(ir::BinaryOp op, ir::NodeId a, ir::NodeId b, bool boolean = false) {
        return node({.kind = ir::NodeKind::binary,
                     .type = boolean ? ir::type_of<bool>() : ir::type_of<std::uint32_t>(),
                     .operands = {a, b, ir::invalid_node, ir::invalid_node},
                     .binary = op});
    }
    void statement(ir::Statement s, ir::BlockId b = 0) { f.block(b).statements.push_back(s); }
    ir::NodeId local(ir::NodeId source, ir::BlockId b = 0) {
        auto id = node({.kind = ir::NodeKind::local, .type = f.node(source).type});
        statement(
            {.kind = ir::StatementKind::declare_local, .operands = {id, source, ir::invalid_node, ir::invalid_node}},
            b);
        return id;
    }
    ir::NodeId read(std::uint32_t parameter, ir::NodeId index, ir::BlockId b = 0) {
        return local(node({.kind = ir::NodeKind::buffer_read,
                           .type = ir::type_of<std::uint32_t>(),
                           .operands = {index, ir::invalid_node, ir::invalid_node, ir::invalid_node},
                           .index = parameter}),
                     b);
    }
    void store(ir::NodeId target, ir::NodeId value, ir::BlockId b = 0) {
        statement(
            {.kind = ir::StatementKind::assign_local, .operands = {target, value, ir::invalid_node, ir::invalid_node}},
            b);
    }
    void write(ir::NodeId index, ir::NodeId value, ir::BlockId b = 0) {
        statement({.kind = ir::StatementKind::buffer_write,
                   .operands = {index, value, ir::invalid_node, ir::invalid_node},
                   .index = 1},
                  b);
    }
    ir::BlockId block() {
        auto id = static_cast<ir::BlockId>(f.blocks.size());
        f.blocks.push_back({.id = id});
        return id;
    }
    void parameters() {
        f.parameters.push_back({"tag", ir::ParameterKind::buffer, ir::type_of<std::uint32_t>(), ir::Access::read});
        f.parameters.push_back(
            {"out", ir::ParameterKind::buffer, ir::type_of<std::uint32_t>(), ir::Access::read_write});
        f.parameters.push_back({"bad", ir::ParameterKind::buffer, ir::type_of<std::uint32_t>(), ir::Access::read});
    }
};
const std::array facts{ir::ImmutableBufferFacts{0, ir::type_of<std::uint32_t>(), 1, {1}}};
// The isolated flow leaves dead storage nodes for the pipeline's normal
// compactor. Remove only structurally unreachable blocks/nodes: no folding,
// branch choice, statement deletion, propagation, or second flow is performed.
void compact_only(ir::Function &f) {
    std::vector<bool> nodes(f.nodes.size()), blocks(f.blocks.size());
    std::function<void(ir::NodeId)> node = [&](ir::NodeId id) {
        if (id == ir::invalid_node || nodes[id]) return;
        nodes[id] = true;
        for (auto operand : f.node(id).operands) node(operand);
    };
    std::function<void(ir::BlockId)> block = [&](ir::BlockId id) {
        if (id == ir::invalid_block || blocks[id]) return;
        blocks[id] = true;
        for (const auto &s : f.block(id).statements) {
            for (auto operand : s.operands) node(operand);
            block(s.body);
            block(s.else_body);
        }
    };
    block(f.entry_block);
    std::vector<ir::NodeId> nm(nodes.size(), ir::invalid_node);
    std::vector<ir::BlockId> bm(blocks.size(), ir::invalid_block);
    std::vector<ir::Node> ns;
    std::vector<ir::Block> bs;
    for (const auto &n : f.nodes)
        if (nodes[n.id]) {
            nm[n.id] = static_cast<ir::NodeId>(ns.size());
            ns.push_back(n);
        }
    for (const auto &b : f.blocks)
        if (blocks[b.id]) {
            bm[b.id] = static_cast<ir::BlockId>(bs.size());
            bs.push_back(b);
        }
    for (auto &n : ns) {
        n.id = nm[n.id];
        for (auto &operand : n.operands)
            if (operand != ir::invalid_node) operand = nm[operand];
    }
    for (auto &b : bs) {
        b.id = bm[b.id];
        for (auto &s : b.statements) {
            for (auto &operand : s.operands)
                if (operand != ir::invalid_node) operand = nm[operand];
            if (s.body != ir::invalid_block) s.body = bm[s.body];
            if (s.else_body != ir::invalid_block) s.else_body = bm[s.else_body];
        }
    }
    f.entry_block = bm[f.entry_block];
    f.nodes = std::move(ns);
    f.blocks = std::move(bs);
}
std::vector<std::uint32_t> execute(Device &device, std::shared_ptr<const ir::Function> f, bool empty_tag = false,
                                   bool expect_fault = false, std::uint32_t tag_word = 1) {
    const std::array tag{tag_word};
    const std::array initial{99u, 99u, 99u, 99u};
    auto input = require(device.create_buffer<std::uint32_t>(empty_tag ? std::span<const std::uint32_t>{}
                                                                       : std::span<const std::uint32_t>{tag}));
    auto output = require(device.create_buffer<std::uint32_t>(initial));
    const std::array<std::uint32_t, 124> accessible{};
    auto bad = require(device.create_buffer<std::uint32_t>(accessible));
    auto pipeline = require(device.implementation()->compile(std::move(f), {.optimize_ir = false}));
    detail::CommandList commands;
    commands.commands.push_back(
        detail::DispatchCommand{pipeline, {input.binding(), output.binding(), bad.binding()}, {1, 1, 1}, {1, 1, 1}});
    auto stream = require(device.implementation()->default_stream());
    auto status = require(detail::submit_commands(device.implementation(), stream, std::move(commands)))->wait();
    if (expect_fault)
        check(!status && status.error().code == ErrorCode::out_of_bounds,
              "establishing condition read no longer faults");
    else
        require(status);
    return require(output.download());
}
Fixture transfer_fixture(bool selected_true, bool has_else) {
    Fixture x;
    x.parameters();
    auto zero = x.constant(0), one = x.constant(1), tag = x.read(0, zero), current = x.local(zero);
    x.f.private_allocations.push_back({ir::type_of<std::uint32_t>(), 1, "slot"});
    auto yes = x.block(), no = x.block();
    x.store(current, x.constant(7), yes);
    x.store(current, x.constant(9), no);
    for (auto [b, v] : std::array{std::pair{yes, 11u}, std::pair{no, 13u}})
        x.statement({.kind = ir::StatementKind::private_write,
                     .operands = {zero, x.constant(v), ir::invalid_node, ir::invalid_node},
                     .index = 0},
                    b);
    // Keep a memory read and an atomic in the unselected arm. Its atomic
    // targets a sentinel slot that no selected path overwrites.
    const auto unreachable = selected_true ? no : yes;
    (void)x.read(2, x.constant(123), unreachable);
    auto atomic = x.node({.kind = ir::NodeKind::atomic_fetch_add,
                          .type = ir::type_of<std::uint32_t>(),
                          .operands = {x.constant(3), one, ir::invalid_node, ir::invalid_node},
                          .index = 1});
    x.statement({.kind = ir::StatementKind::expression,
                 .operands = {atomic, ir::invalid_node, ir::invalid_node, ir::invalid_node}},
                unreachable);
    x.statement({.kind = ir::StatementKind::if_,
                 .operands = {x.binary(ir::BinaryOp::equal, tag, one, true), ir::invalid_node, ir::invalid_node,
                              ir::invalid_node},
                 .body = yes,
                 .else_body = has_else ? no : ir::invalid_block});
    x.write(zero, current);
    auto saved = x.local(x.node({.kind = ir::NodeKind::private_read,
                                 .type = ir::type_of<std::uint32_t>(),
                                 .operands = {zero, ir::invalid_node, ir::invalid_node, ir::invalid_node},
                                 .index = 0}));
    x.write(one, saved);
    return x;
}
void same_flow_case(Device &device, bool selected_true, bool has_else) {
    const auto tag_word = selected_true ? 1u : 0u;
    const auto expected_local = selected_true ? 7u : has_else ? 9u : 0u;
    const auto expected_private = selected_true ? 11u : has_else ? 13u : 0u;
    const std::array case_facts{ir::ImmutableBufferFacts{0, ir::type_of<std::uint32_t>(), 1, {tag_word}}};
    auto x = transfer_fixture(selected_true, has_else);
    require(ir::validate(x.f));
    auto generic = std::make_shared<ir::Function>(x.f);
    ir::OptimizationStatistics stats;
    ir::OptimizationOptions options{.immutable_buffers = case_facts};
    ir::detail::StructuredDataflow flow{x.f, stats, options};
    check(flow.run(), "fixture did not transform");
    compact_only(x.f);
    require(ir::validate(x.f));
    std::array<bool, 2> exact{};
    for (const auto &s : x.f.block(0).statements)
        if (s.kind == ir::StatementKind::buffer_write) {
            const auto &index = x.f.node(s.operands[0]), &value = x.f.node(s.operands[1]);
            if (index.kind == ir::NodeKind::constant && index.immediate[0] < 2)
                exact[index.immediate[0]] =
                    value.kind == ir::NodeKind::constant &&
                    value.immediate[0] == (index.immediate[0] ? expected_private : expected_local);
        }
    std::cout << "single_flow tag=" << tag_word << " else=" << has_else << " local=" << exact[0]
              << " private=" << exact[1] << " branches=" << stats.branches_removed << '\n';
    check(exact[0] && exact[1] && stats.branches_removed == 1,
          "newly literal arm was not transferred in the same flow");
    const auto first_flow = execute(device, std::make_shared<ir::Function>(x.f), false, false, tag_word);
    check(first_flow == execute(device, generic, false, false, tag_word) && first_flow[0] == expected_local &&
              first_flow[1] == expected_private,
          "single-flow output differs before later CFG/flow cleanup");
    const auto prepared = require(ir::prepare_function(generic, {.immutable_buffers = case_facts}));
    const auto expected = execute(device, generic, false, false, tag_word),
               actual = execute(device, prepared.function, false, false, tag_word);
    check(expected == actual && actual[0] == expected_local && actual[1] == expected_private,
          "selected stores/effects differ from independent oracle");
    auto interpreter_device = interpreter::create_device();
    const auto after_fault = execute(interpreter_device, prepared.function, true, true);
    check(after_fault == std::vector<std::uint32_t>{99, 99, 99, 99},
          "a later effect preceded the establishing read fault");
    require(codegen::compile_msl(*prepared.function));
}
void same_flow(Device &device) {
    same_flow_case(device, true, true);
    same_flow_case(device, false, true);
    same_flow_case(device, false, false);
}
void exits(Device &device) {
    for (auto exit : {ir::StatementKind::break_, ir::StatementKind::continue_, ir::StatementKind::return_}) {
        Fixture x;
        x.parameters();
        auto zero = x.constant(0), one = x.constant(1), tag = x.read(0, zero), count = x.local(zero);
        x.write(zero, x.constant(17));
        auto body = x.block(), chosen = x.block();
        auto induction = x.node({.kind = ir::NodeKind::local, .type = ir::type_of<std::uint32_t>()});
        x.store(count, x.binary(ir::BinaryOp::add, count, one), body);
        x.statement({.kind = exit}, chosen);
        // Valid but never executed: neither their effects nor facts may flow out.
        x.write(zero, x.constant(999), chosen);
        x.statement({.kind = ir::StatementKind::if_,
                     .operands = {x.binary(ir::BinaryOp::equal, tag, one, true), ir::invalid_node, ir::invalid_node,
                                  ir::invalid_node},
                     .body = chosen},
                    body);
        x.store(count, x.binary(ir::BinaryOp::add, count, x.constant(100)), body);
        x.write(zero, x.constant(888), body);
        x.statement({.kind = ir::StatementKind::for_, .operands = {induction, zero, x.constant(3), one}, .body = body});
        x.write(zero, count);
        auto source = std::make_shared<ir::Function>(x.f);
        auto prepared = require(ir::prepare_function(source, {.immutable_buffers = facts}));
        auto expected = execute(device, source), actual = execute(device, prepared.function);
        auto oracle = exit == ir::StatementKind::break_ ? 1u : exit == ir::StatementKind::continue_ ? 3u : 17u;
        check(expected == actual && actual[0] == oracle,
              "selected break/continue/return changed exit or trailing effects");
        require(codegen::compile_msl(*prepared.function));
    }
}
void guard_sink(Device &device) {
    Kernel1D kernel = [](BufferRead<std::uint32_t> tag, BufferRead<float> coefficients, BufferWrite<float> output) {
        if_else(
            tag.read(0u) == 1u,
            [&] {
                const auto coefficient = coefficients.read(dispatch_id().x);
                const auto exponent = -coefficient * 2.f;
                const auto attenuation = runes::exp(exponent);
                output.write(dispatch_id().x, attenuation);
            },
            [&] { output.write(dispatch_id().x, 99.f); });
    };
    const std::array guard_facts{
        facts[0], ir::ImmutableBufferFacts{1, ir::type_of<float>(), 2, {0, std::bit_cast<std::uint32_t>(.2f)}}};
    auto prepared = require(ir::prepare_function(kernel.ir_ptr(), {.immutable_buffers = guard_facts}));
    check(prepared.diagnostics.optimizations.value_classes_specialized > 0,
          "guard-sinking fixture did not create a mixed-value guard");
    require(ir::validate(*prepared.function));
    require(codegen::compile_msl(*prepared.function));
    const std::array words{1u};
    const std::array values{0.f, .2f};
    auto tag = require(device.create_buffer<std::uint32_t>(words));
    auto coefficients = require(device.create_buffer<float>(values));
    std::array<std::vector<float>, 2> results;
    for (unsigned mode = 0; mode < 2; ++mode) {
        auto output = device.create_buffer<float>(2);
        auto pipeline = require(
            device.implementation()->compile(mode ? prepared.function : kernel.ir_ptr(), {.optimize_ir = false}));
        detail::CommandList commands;
        commands.commands.push_back(detail::DispatchCommand{
            pipeline, {tag.binding(), coefficients.binding(), output.binding()}, {2, 1, 1}, {1, 1, 1}});
        auto stream = require(device.implementation()->default_stream());
        require(require(detail::submit_commands(device.implementation(), stream, std::move(commands)))->wait());
        results[mode] = require(output.download());
    }
    check(results[0] == results[1] && results[1][0] == 1.f && results[1][1] < 1.f,
          "guard parent remapping changed mixed exponent execution");
}

void nested_unroll_order(Device &device) {
    Fixture x;
    x.parameters();
    auto zero = x.constant(0), one = x.constant(1), tag = x.read(0, zero), acc = x.local(zero);
    x.f.private_allocations.push_back({ir::type_of<std::uint32_t>(), 1, "order"});
    auto yes = x.block(), no = x.block(), body = x.block(), low = x.block(), high = x.block();
    auto nested_yes = x.block(), nested_no = x.block();
    auto i = x.node({.kind = ir::NodeKind::local, .type = ir::type_of<std::uint32_t>()});
    auto append = [&](ir::BlockId b, ir::NodeId digit) {
        x.store(acc, x.binary(ir::BinaryOp::add, x.binary(ir::BinaryOp::multiply, acc, x.constant(17)), digit), b);
    };
    append(body, x.binary(ir::BinaryOp::add, i, one));
    append(low, x.constant(5));
    append(nested_yes, x.constant(11));
    append(nested_no, x.constant(99));
    x.statement({.kind = ir::StatementKind::if_,
                 .operands = {x.binary(ir::BinaryOp::equal, tag, one, true), ir::invalid_node, ir::invalid_node,
                              ir::invalid_node},
                 .body = nested_yes,
                 .else_body = nested_no},
                low);
    append(high, x.constant(7));
    x.statement({.kind = ir::StatementKind::if_,
                 .operands = {x.binary(ir::BinaryOp::less, i, x.constant(2), true), ir::invalid_node, ir::invalid_node,
                              ir::invalid_node},
                 .body = low,
                 .else_body = high},
                body);
    x.statement({.kind = ir::StatementKind::private_write,
                 .operands = {zero, acc, ir::invalid_node, ir::invalid_node},
                 .index = 0},
                body);
    append(body, x.constant(9));
    x.statement({.kind = ir::StatementKind::for_, .operands = {i, zero, x.constant(3), one}, .body = body}, yes);
    append(yes, x.constant(13));
    append(no, x.constant(98));
    x.statement({.kind = ir::StatementKind::if_,
                 .operands = {x.binary(ir::BinaryOp::equal, tag, one, true), ir::invalid_node, ir::invalid_node,
                              ir::invalid_node},
                 .body = yes,
                 .else_body = no});
    append(0, x.constant(17));
    x.write(zero, acc);
    auto saved = x.local(x.node({.kind = ir::NodeKind::private_read,
                                 .type = ir::type_of<std::uint32_t>(),
                                 .operands = {zero, ir::invalid_node, ir::invalid_node, ir::invalid_node},
                                 .index = 0}));
    x.write(one, saved);
    require(ir::validate(x.f));
    auto generic = std::make_shared<ir::Function>(x.f);
    std::uint32_t oracle = 0, saved_oracle = 0;
    auto digit = [&](unsigned value) { oracle = oracle * 17u + value; };
    for (unsigned j = 0; j < 3; ++j) {
        digit(j + 1);
        if (j < 2) {
            digit(5);
            digit(11);
        } else
            digit(7);
        saved_oracle = oracle;
        digit(9);
    }
    digit(13);
    digit(17);
    ir::OptimizationStatistics stats;
    ir::OptimizationOptions options{.immutable_buffers = facts};
    ir::detail::StructuredDataflow flow{x.f, stats, options};
    check(flow.run(), "nested-order did not transform");
    compact_only(x.f);
    require(ir::validate(x.f));
    for (const auto &b : x.f.blocks)
        for (const auto &s : b.statements)
            check(s.kind != ir::StatementKind::for_, "nested-order loop did not unroll in first flow");
    const auto raw = execute(device, generic), first = execute(device, std::make_shared<ir::Function>(x.f));
    auto prepared = require(ir::prepare_function(generic, {.immutable_buffers = facts}));
    const auto final = execute(device, prepared.function);
    check(raw == first && raw == final && final[0] == oracle && final[1] == saved_oracle,
          "nested selected arms / unrolled continuation changed independent order oracle");
    std::cout << "nested_order oracle=" << oracle << " saved=" << saved_oracle
              << " first_flow_branches=" << stats.branches_removed << '\n';
}
void run(Device &device) {
    same_flow(device);
    exits(device);
    nested_unroll_order(device);
    guard_sink(device);
}
} // namespace literal_transfer
namespace runtime_retention {
template <class T> T get(std::expected<T, Error> v) {
    if (!v) throw std::runtime_error(v.error().describe());
    return std::move(*v);
}
void get(std::expected<void, Error> v) {
    if (!v) throw std::runtime_error(v.error().describe());
}
void check(bool ok, const char *text) {
    if (!ok) throw std::runtime_error(text);
}
struct F {
    ir::Function f;
    ir::Type u = ir::type_of<std::uint32_t>(), b = ir::type_of<bool>(), fp = ir::type_of<float>();
    F() {
        f.blocks.push_back({.id = 0});
        f.parameters = {{"immutable", ir::ParameterKind::buffer, u, ir::Access::read},
                        {"mutable", ir::ParameterKind::buffer, u, ir::Access::read_write},
                        {"out", ir::ParameterKind::buffer, u, ir::Access::write}};
    }
    ir::NodeId n(ir::Node x) {
        x.id = static_cast<ir::NodeId>(f.nodes.size());
        f.nodes.push_back(x);
        return x.id;
    }
    ir::NodeId c(unsigned w, ir::Type t = {ir::ScalarKind::u32}) {
        return n({.kind = ir::NodeKind::constant, .type = t, .immediate = {w}});
    }
    ir::BlockId block() {
        auto id = static_cast<ir::BlockId>(f.blocks.size());
        f.blocks.push_back({.id = id});
        return id;
    }
    void s(ir::Statement x, ir::BlockId block = 0) { f.block(block).statements.push_back(x); }
    ir::NodeId local(ir::NodeId v, ir::BlockId block = 0) {
        auto id = n({.kind = ir::NodeKind::local, .type = f.node(v).type});
        s({.kind = ir::StatementKind::declare_local, .operands = {id, v, ir::invalid_node, ir::invalid_node}}, block);
        return id;
    }
    ir::NodeId read(unsigned parameter, unsigned index) {
        return local(n({.kind = ir::NodeKind::buffer_read,
                        .type = u,
                        .operands = {c(index), ir::invalid_node, ir::invalid_node, ir::invalid_node},
                        .index = parameter}));
    }
    ir::NodeId op(ir::BinaryOp op, ir::NodeId a, ir::NodeId rhs, ir::Type t = {ir::ScalarKind::u32}) {
        return n({.kind = ir::NodeKind::binary,
                  .type = t,
                  .operands = {a, rhs, ir::invalid_node, ir::invalid_node},
                  .binary = op});
    }
    ir::NodeId cast(ir::NodeId id, ir::Type t, bool bits = true) {
        return n({.kind = bits ? ir::NodeKind::bitcast : ir::NodeKind::cast,
                  .type = t,
                  .operands = {id, ir::invalid_node, ir::invalid_node, ir::invalid_node}});
    }
    void write(unsigned slot, ir::NodeId v, ir::BlockId block = 0, unsigned parameter = 2) {
        s({.kind = ir::StatementKind::buffer_write,
           .operands = {c(slot), v, ir::invalid_node, ir::invalid_node},
           .index = parameter},
          block);
    }
    ir::NodeId underflow(ir::NodeId bits) {
        auto v = cast(bits, fp);
        return cast(
            op(ir::BinaryOp::multiply, op(ir::BinaryOp::multiply, v, c(0x3f000000u, fp), fp), c(0x7e800000u, fp), fp),
            u);
    }
};
const std::array facts{ir::ImmutableBufferFacts{0, ir::type_of<std::uint32_t>(), 3, {1, 0x00800000u, 17}}};
F fixture(unsigned mode) {
    F x;
    auto tag = x.read(0, 0), bits = x.read(0, 1), zero = x.c(0);
    auto yes = x.block(), no = x.block();
    x.s({.kind = ir::StatementKind::if_,
         .operands = {x.op(ir::BinaryOp::equal, tag, x.c(1), x.b), ir::invalid_node, ir::invalid_node,
                      ir::invalid_node},
         .body = yes,
         .else_body = no});
    x.write(0, x.c(7), yes);
    x.write(0, x.c(9), no);
    if (mode == 1 || mode == 2) {
        const bool shared = mode == 2;
        if (shared)
            x.f.shared_allocations.push_back({.element_type = x.u, .count = 1});
        else
            x.f.private_allocations.push_back({.element_type = x.u, .count = 1});
        x.s({.kind = shared ? ir::StatementKind::shared_write : ir::StatementKind::private_write,
             .operands = {zero, bits, ir::invalid_node, ir::invalid_node},
             .index = 0});
        if (shared) x.s({.kind = ir::StatementKind::barrier});
        bits = x.local(x.n({.kind = shared ? ir::NodeKind::shared_read : ir::NodeKind::private_read,
                            .type = x.u,
                            .operands = {zero, ir::invalid_node, ir::invalid_node, ir::invalid_node},
                            .index = 0}));
    }
    if (mode == 3) {
        // Mutable aliases are opaque. The store and reread cannot introduce
        // the immutable float bits as a native constant or cross the write.
        x.write(0, bits, 0, 1);
        bits = x.read(1, 0);
    }
    if (mode == 4) {
        auto induction = x.n({.kind = ir::NodeKind::local, .type = x.u});
        auto body = x.block();
        auto temp = x.local(bits);
        x.s({.kind = ir::StatementKind::assign_local, .operands = {temp, bits, ir::invalid_node, ir::invalid_node}},
            body);
        x.s({.kind = ir::StatementKind::for_, .operands = {induction, zero, x.c(1), x.c(1)}, .body = body});
        bits = temp;
    }
    if (mode == 8 || mode == 9) {
        auto yes = x.block(), no = x.block();
        auto cond = x.op(ir::BinaryOp::equal, tag, x.c(1), x.b);
        auto dynamic = x.cast(x.read(1, 0), x.fp), minimum = x.c(0x00800000u, x.fp);
        ir::NodeId result;
        if (mode == 9) {
            x.f.private_allocations.push_back({.element_type = x.fp, .count = 1});
            result = x.n({.kind = ir::NodeKind::private_read,
                          .type = x.fp,
                          .operands = {zero, ir::invalid_node, ir::invalid_node, ir::invalid_node},
                          .index = 0});
        } else
            result = x.local(x.c(0, x.fp));
        for (auto [body, value] : std::array{std::pair{yes, minimum}, std::pair{no, dynamic}})
            x.s({.kind = mode == 9 ? ir::StatementKind::private_write : ir::StatementKind::assign_local,
                 .operands = {mode == 9 ? zero : result, value, ir::invalid_node, ir::invalid_node},
                 .index = 0},
                body);
        x.s({.kind = ir::StatementKind::if_,
             .operands = {cond, ir::invalid_node, ir::invalid_node, ir::invalid_node},
             .body = yes,
             .else_body = no});
        if (mode == 9) result = x.local(result);
        bits = x.cast(result, x.u);
    }
    if (mode == 5) {
        // Numeric uint->float must also remain opaque; no bitcast-only rule.
        x.write(1, x.cast(x.cast(x.read(0, 2), x.fp, false), x.u));
    } else
        x.write(1, x.underflow(bits));
    if (mode == 6) {
        auto atom = x.n({.kind = ir::NodeKind::atomic_fetch_add,
                         .type = x.u,
                         .operands = {zero, x.c(1), ir::invalid_node, ir::invalid_node},
                         .index = 1});
        x.s({.kind = ir::StatementKind::expression,
             .operands = {atom, ir::invalid_node, ir::invalid_node, ir::invalid_node}});
        x.write(2, x.read(1, 0));
    }
    if (mode == 7) {
        // An early exit is deliberately an all-retain fallback, not an
        // incompletely modeled control-dependence graph.
        auto exit = x.block();
        x.s({.kind = ir::StatementKind::return_}, exit);
        x.s({.kind = ir::StatementKind::if_,
             .operands = {x.op(ir::BinaryOp::equal, tag, x.c(0), x.b), ir::invalid_node, ir::invalid_node,
                          ir::invalid_node},
             .body = exit});
    }
    if (mode == 10) {
        auto value = x.local(bits), induction = x.n({.kind = ir::NodeKind::local, .type = x.u});
        auto body = x.block();
        x.s({.kind = ir::StatementKind::assign_local,
             .operands = {value, x.op(ir::BinaryOp::add, value, x.c(1)), ir::invalid_node, ir::invalid_node}},
            body);
        x.s({.kind = ir::StatementKind::for_, .operands = {induction, zero, x.c(3), x.c(1)}, .body = body});
        x.write(2, value);
    }
    if (mode == 11) {
        // begin is table-derived 1, so the original full-retain fact analysis
        // removes this zero-trip loop before checking retained induction.
        auto induction = x.n({.kind = ir::NodeKind::local, .type = x.u});
        auto body = x.block();
        x.write(2, x.c(99), body);
        x.s({.kind = ir::StatementKind::for_, .operands = {induction, tag, x.c(1), x.c(1)}, .body = body});
    }
    return x;
}
std::vector<std::uint32_t> execute(const Device &d, std::shared_ptr<const ir::Function> f) {
    auto table = get(d.create_buffer<std::uint32_t>(std::array{1u, 0x00800000u, 17u}));
    auto memory = get(d.create_buffer<std::uint32_t>(std::array{41u}));
    auto out = d.create_buffer<std::uint32_t>(3);
    auto p = get(d.implementation()->compile(f, {.optimize_ir = false}));
    detail::CommandList commands;
    commands.commands.push_back(
        detail::DispatchCommand{p, {table.binding(), memory.binding(), out.binding()}, {1, 1, 1}, {1, 1, 1}});
    auto stream = get(d.implementation()->default_stream());
    get(get(detail::submit_commands(d.implementation(), stream, std::move(commands)))->wait());
    return get(out.download());
}
// A standalone flow pass can leave dead private-read nodes for the following
// production CFG/DCE pass. Remove only unreachable expression nodes here; do
// not perform any value folding, statement deletion or branch simplification.
void remove_dead_nodes(ir::Function &f) {
    std::vector<bool> live(f.nodes.size());
    std::vector<ir::NodeId> work;
    for (auto &b : f.blocks)
        for (auto &s : b.statements)
            for (auto id : s.operands)
                if (id != ir::invalid_node) work.push_back(id);
    while (!work.empty()) {
        auto id = work.back();
        work.pop_back();
        if (live[id]) continue;
        live[id] = true;
        for (auto a : f.node(id).operands)
            if (a != ir::invalid_node) work.push_back(a);
    }
    std::vector<ir::NodeId> map(f.nodes.size(), ir::invalid_node);
    std::vector<ir::Node> nodes;
    for (auto n : f.nodes)
        if (live[n.id]) {
            map[n.id] = static_cast<ir::NodeId>(nodes.size());
            n.id = map[n.id];
            nodes.push_back(n);
        }
    for (auto &n : nodes)
        for (auto &a : n.operands)
            if (a != ir::invalid_node) a = map[a];
    for (auto &b : f.blocks)
        for (auto &s : b.statements)
            for (auto &a : s.operands)
                if (a != ir::invalid_node) a = map[a];
    f.nodes = std::move(nodes);
}
void run(Device &d) {
    for (unsigned mode = 0; mode < 12; ++mode) {
        auto x = fixture(mode);
        get(ir::validate(x.f));
        auto original = std::make_shared<const ir::Function>(x.f);
        ir::OptimizationStatistics stats;
        ir::OptimizationOptions options{.immutable_buffers = facts};
        // Model a preceding round's genuine inspection exhaustion. Numerical
        // transfer stops, while runtime CSE and exact memory effects remain.
        ir::detail::StructuredDataflow flow(x.f, stats, options, true);
        flow.run();
        remove_dead_nodes(x.f);
        get(ir::validate(x.f));
        for (const auto &s : x.f.block(0).statements)
            if (s.kind == ir::StatementKind::if_)
                check(x.f.node(s.operands[0]).kind != ir::NodeKind::constant,
                      "full-retain exposed a table-derived predicate");
        for (const auto &n : x.f.nodes)
            check(!(mode < 8 && n.kind == ir::NodeKind::constant && n.immediate[0] == 0x00800000u),
                  "immutable floating source leaked as a new literal");
        if (mode == 1) check(x.f.private_allocations.empty(), "static private scalarization was lost");
        if (mode == 4 || mode == 11) {
            bool loop = false;
            for (const auto &s : x.f.block(0).statements) loop |= s.kind == ir::StatementKind::for_;
            check(loop, "runtime-only transfer removed a protected or zero-trip loop");
        }
        auto result = std::make_shared<const ir::Function>(std::move(x.f));
        auto before = execute(d, original), after = execute(d, result);
        check(before == after, "runtime-only transfer changed native output words");
        check(after[0] == 7, "independent integer tag oracle differs");
        if (mode == 6) check(after[2] == 42, "atomic effect oracle differs");
        if (mode == 10) check(after[2] == 0x00800003u, "loop carried a stale pre-loop snapshot alias");
        if (mode == 11) check(after[2] == 0, "retained zero-trip loop executed a store");
    }
}
} // namespace runtime_retention
// Same-backend raw-word oracle, with independent observable counter and early-exit checks.
// Modes 4 and 8 reproduce the original nested and single-level continue exposure regression.
namespace nested_exposure {
template <class T> T get(std::expected<T, Error> v) {
    if (!v) throw std::runtime_error(v.error().describe());
    return std::move(*v);
}
void get(std::expected<void, Error> v) {
    if (!v) throw std::runtime_error(v.error().describe());
}
void check(bool ok, const char *text) {
    if (!ok) throw std::runtime_error(text);
}
struct F {
    ir::Function f;
    ir::NodeId tracked_initial = ir::invalid_node;
    ir::Type u = ir::type_of<std::uint32_t>(), b = ir::type_of<bool>(), fp = ir::type_of<float>();
    F() {
        f.blocks.push_back({.id = 0});
        f.parameters = {{"immutable", ir::ParameterKind::buffer, u, ir::Access::read},
                        {"mutable", ir::ParameterKind::buffer, u, ir::Access::read_write},
                        {"out", ir::ParameterKind::buffer, u, ir::Access::write}};
    }
    ir::NodeId n(ir::Node x) {
        x.id = static_cast<ir::NodeId>(f.nodes.size());
        f.nodes.push_back(x);
        return x.id;
    }
    ir::NodeId c(unsigned w, ir::Type t = {ir::ScalarKind::u32}) {
        return n({.kind = ir::NodeKind::constant, .type = t, .immediate = {w}});
    }
    ir::BlockId block() {
        auto id = static_cast<ir::BlockId>(f.blocks.size());
        f.blocks.push_back({.id = id});
        return id;
    }
    void s(ir::Statement x, ir::BlockId block = 0) { f.block(block).statements.push_back(x); }
    ir::NodeId local(ir::NodeId v, ir::BlockId block = 0) {
        auto id = n({.kind = ir::NodeKind::local, .type = f.node(v).type});
        s({.kind = ir::StatementKind::declare_local, .operands = {id, v, ir::invalid_node, ir::invalid_node}}, block);
        return id;
    }
    ir::NodeId read(unsigned parameter, unsigned index) {
        return local(n({.kind = ir::NodeKind::buffer_read,
                        .type = u,
                        .operands = {c(index), ir::invalid_node, ir::invalid_node, ir::invalid_node},
                        .index = parameter}));
    }
    ir::NodeId op(ir::BinaryOp op, ir::NodeId a, ir::NodeId rhs, ir::Type t = {ir::ScalarKind::u32}) {
        return n({.kind = ir::NodeKind::binary,
                  .type = t,
                  .operands = {a, rhs, ir::invalid_node, ir::invalid_node},
                  .binary = op});
    }
    ir::NodeId cast(ir::NodeId id, ir::Type t, bool bits = true) {
        return n({.kind = bits ? ir::NodeKind::bitcast : ir::NodeKind::cast,
                  .type = t,
                  .operands = {id, ir::invalid_node, ir::invalid_node, ir::invalid_node}});
    }
    void write(unsigned slot, ir::NodeId v, ir::BlockId block = 0, unsigned parameter = 2) {
        s({.kind = ir::StatementKind::buffer_write,
           .operands = {c(slot), v, ir::invalid_node, ir::invalid_node},
           .index = parameter},
          block);
    }
};
const std::array facts{ir::ImmutableBufferFacts{0, ir::type_of<std::uint32_t>(), 3, {1, 0x00800000u, 17}}};
std::vector<std::uint32_t> execute(const Device &d, std::shared_ptr<const ir::Function> f) {
    auto table = get(d.create_buffer<std::uint32_t>(std::array{1u, 0x00800000u, 17u}));
    auto memory = get(d.create_buffer<std::uint32_t>(std::array{41u}));
    auto out = d.create_buffer<std::uint32_t>(3);
    auto p = get(d.implementation()->compile(f, {.optimize_ir = false}));
    detail::CommandList commands;
    commands.commands.push_back(
        detail::DispatchCommand{p, {table.binding(), memory.binding(), out.binding()}, {1, 1, 1}, {1, 1, 1}});
    auto stream = get(d.implementation()->default_stream());
    get(get(detail::submit_commands(d.implementation(), stream, std::move(commands)))->wait());
    return get(out.download());
}
// A standalone flow pass can leave dead private-read nodes for the following
// production CFG/DCE pass. Remove only unreachable expression nodes here; do
// not perform any value folding, statement deletion or branch simplification.
void remove_dead_nodes(ir::Function &f) {
    std::vector<bool> live(f.nodes.size());
    std::vector<ir::NodeId> work;
    for (auto &b : f.blocks)
        for (auto &s : b.statements)
            for (auto id : s.operands)
                if (id != ir::invalid_node) work.push_back(id);
    while (!work.empty()) {
        auto id = work.back();
        work.pop_back();
        if (live[id]) continue;
        live[id] = true;
        for (auto a : f.node(id).operands)
            if (a != ir::invalid_node) work.push_back(a);
    }
    std::vector<ir::NodeId> map(f.nodes.size(), ir::invalid_node);
    std::vector<ir::Node> nodes;
    for (auto n : f.nodes)
        if (live[n.id]) {
            map[n.id] = static_cast<ir::NodeId>(nodes.size());
            n.id = map[n.id];
            nodes.push_back(n);
        }
    for (auto &n : nodes)
        for (auto &a : n.operands)
            if (a != ir::invalid_node) a = map[a];
    for (auto &b : f.blocks)
        for (auto &s : b.statements)
            for (auto &a : s.operands)
                if (a != ir::invalid_node) a = map[a];
    f.nodes = std::move(nodes);
}
F make(unsigned mode) {
    const bool single = mode >= 8;
    if (single) mode -= 4;
    F x;
    auto z = x.c(0), one = x.c(1);
    auto cf = [&](unsigned w) { return x.c(w, x.fp); };
    auto bits = x.read(0, 1), dynamic = x.read(1, 0);
    auto value = x.local(x.op(ir::BinaryOp::multiply, x.cast(bits, x.fp), cf(0x43800000), x.fp));
    x.tracked_initial = value;
    auto counter = x.local(z), tail = x.local(z), remaining = x.local(x.c(16));
    auto outer = single ? 0u : x.block(), inner = x.block();
    auto oi = x.n({.kind = ir::NodeKind::local, .type = x.u}), i = x.n({.kind = ir::NodeKind::local, .type = x.u});
    x.s({.kind = ir::StatementKind::assign_local,
         .operands = {counter, x.op(ir::BinaryOp::add, counter, one), ir::invalid_node, ir::invalid_node}},
        outer);
    const bool private_float = mode == 1, private_integer = mode == 2;
    if (private_float || private_integer) {
        x.f.private_allocations.push_back({private_float ? x.fp : x.u, 1, "nested"});
        x.s({.kind = ir::StatementKind::private_write,
             .operands = {z, private_float ? value : z, ir::invalid_node, ir::invalid_node},
             .index = 0});
    }
    auto read_private = [&](ir::Type type) {
        return x.n({.kind = ir::NodeKind::private_read,
                    .type = type,
                    .operands = {z, ir::invalid_node, ir::invalid_node, ir::invalid_node},
                    .index = 0});
    };
    if (mode == 5 || mode == 7) {
        auto stop = x.block();
        if (mode == 7) x.write(0, x.cast(x.op(ir::BinaryOp::multiply, value, cf(0x7e800000), x.fp), x.u), stop);
        x.s({.kind = mode == 5 ? ir::StatementKind::break_ : ir::StatementKind::return_}, stop);
        x.s({.kind = ir::StatementKind::if_,
             .operands = {x.op(ir::BinaryOp::equal, i, x.c(8), x.b), ir::invalid_node, ir::invalid_node,
                          ir::invalid_node},
             .body = stop},
            inner);
    }
    auto source = private_float ? x.local(read_private(x.fp), inner) : value;
    if (private_integer) {
        auto converted = x.cast(x.op(ir::BinaryOp::add, bits, i), x.fp);
        auto result = x.cast(x.op(ir::BinaryOp::multiply, x.op(ir::BinaryOp::multiply, converted, cf(0x3f000000), x.fp),
                                  cf(0x7e800000), x.fp),
                             x.u);
        x.s({.kind = ir::StatementKind::private_write,
             .operands = {z, result, ir::invalid_node, ir::invalid_node},
             .index = 0},
            inner);
    } else if (private_float) {
        x.s({.kind = ir::StatementKind::private_write,
             .operands = {z, x.op(ir::BinaryOp::multiply, source, cf(0x3f000000), x.fp), ir::invalid_node,
                          ir::invalid_node},
             .index = 0},
            inner);
    } else if (mode == 3) {
        auto yes = x.block(), no = x.block();
        x.s({.kind = ir::StatementKind::assign_local,
             .operands = {value, x.op(ir::BinaryOp::multiply, value, cf(0x3f000000), x.fp), ir::invalid_node,
                          ir::invalid_node}},
            yes);
        x.s({.kind = ir::StatementKind::assign_local,
             .operands = {value, x.op(ir::BinaryOp::multiply, value, cf(0x3e800000), x.fp), ir::invalid_node,
                          ir::invalid_node}},
            no);
        x.s({.kind = ir::StatementKind::if_,
             .operands = {x.op(ir::BinaryOp::not_equal, dynamic, z, x.b), ir::invalid_node, ir::invalid_node,
                          ir::invalid_node},
             .body = yes,
             .else_body = no},
            inner);
    } else {
        x.s({.kind = ir::StatementKind::assign_local,
             .operands = {value, x.op(ir::BinaryOp::multiply, value, cf(0x3f000000), x.fp), ir::invalid_node,
                          ir::invalid_node}},
            inner);
    }
    if (mode == 4) {
        auto skip = x.block();
        x.s({.kind = ir::StatementKind::continue_}, skip);
        x.s({.kind = ir::StatementKind::if_,
             .operands = {x.op(ir::BinaryOp::less, i, x.c(8), x.b), ir::invalid_node, ir::invalid_node,
                          ir::invalid_node},
             .body = skip},
            inner);
    }
    x.s({.kind = ir::StatementKind::assign_local,
         .operands = {tail, x.op(ir::BinaryOp::add, tail, one), ir::invalid_node, ir::invalid_node}},
        inner);
    if (mode == 6) {
        x.s({.kind = ir::StatementKind::assign_local,
             .operands = {remaining, x.op(ir::BinaryOp::subtract, remaining, one), ir::invalid_node, ir::invalid_node}},
            inner);
        x.s({.kind = ir::StatementKind::while_,
             .operands = {x.op(ir::BinaryOp::greater, remaining, z, x.b), ir::invalid_node, ir::invalid_node,
                          ir::invalid_node},
             .body = inner},
            outer);
    } else
        x.s({.kind = ir::StatementKind::for_, .operands = {i, z, x.c(16), one}, .body = inner}, outer);
    if (!single) x.s({.kind = ir::StatementKind::for_, .operands = {oi, z, one, one}, .body = outer});
    if (private_integer)
        x.write(0, read_private(x.u));
    else
        x.write(0,
                x.cast(x.op(ir::BinaryOp::multiply, private_float ? read_private(x.fp) : value, cf(0x7e800000), x.fp),
                       x.u));
    x.write(1, tail);
    x.write(2, counter);
    return x;
}
void run(Device &d) {
    for (unsigned mode = 0; mode < 10; ++mode) {
        try {
            const unsigned kind = mode >= 8 ? mode - 4 : mode;
            auto x = make(mode);
            get(ir::validate(x.f));
            auto original = std::make_shared<const ir::Function>(x.f);
            ir::OptimizationStatistics stats;
            ir::OptimizationOptions options{.immutable_buffers = facts};
            ir::detail::StructuredDataflow flow(x.f, stats, options);
            flow.run();
            if (kind != 2) {
                bool found = false;
                for (auto &block : x.f.blocks) {
                    for (auto &statement : block.statements) {
                        if (statement.kind == ir::StatementKind::declare_local &&
                            statement.operands[0] == x.tracked_initial) {
                            found = true;
                            check(x.f.node(statement.operands[1]).kind != ir::NodeKind::constant,
                                  "runtime float initial source became a new literal");
                        }
                    }
                }
                check(found, "tracked initial declaration disappeared");
            }
            remove_dead_nodes(x.f);
            get(ir::validate(x.f));
            for (const auto &node : x.f.nodes)
                check(!(node.kind == ir::NodeKind::constant && node.immediate[0] == 0x00800000u),
                      "later-trip exposure created minnormal literal");
            auto prepared = std::make_shared<const ir::Function>(std::move(x.f));
            auto raw = execute(d, original);
            auto optimized = execute(d, prepared);
            check(raw == optimized, "optimization changed same-backend raw outputs");
            const auto expected_tail = kind == 7 ? 0u : kind == 4 || kind == 5 ? 8u : 16u;
            check(optimized[1] == expected_tail && optimized[2] == (kind == 7 ? 0u : 1u),
                  "effect order/count independent oracle differs");
            if (kind == 5 || kind == 7) check(optimized[0] == 0x3f800000u, "early-exit finite result oracle differs");
        } catch (const std::exception &error) {
            throw std::runtime_error("loop exposure mode " + std::to_string(mode) + ": " + error.what());
        }
    }
}
} // namespace nested_exposure
namespace exit_transfer {
using namespace nested_exposure;
F fixture(unsigned mode) {
    F x;
    const auto zero = x.c(0), one = x.c(1);
    const auto tag = x.read(0, 0), bits = x.read(0, 1), dynamic = x.read(1, 0);
    const auto initial = mode == 2 || mode == 3
                             ? x.op(ir::BinaryOp::multiply, x.cast(bits, x.fp), x.c(0x43800000u, x.fp), x.fp)
                             : x.op(ir::BinaryOp::multiply, x.cast(tag, x.fp, false), x.c(0x41800000u, x.fp), x.fp);
    const auto value = x.local(initial), count = x.local(zero), remaining = x.local(x.c(16));
    x.write(2, x.c(123));
    auto assign = [&](ir::NodeId local, ir::NodeId v, ir::BlockId b) {
        x.s({.kind = ir::StatementKind::assign_local, .operands = {local, v, ir::invalid_node, ir::invalid_node}}, b);
    };
    auto add = [&](unsigned n, ir::BlockId b) { assign(count, x.op(ir::BinaryOp::add, count, x.c(n)), b); };
    auto multiply = [&](std::uint32_t factor, ir::BlockId b) {
        assign(value, x.op(ir::BinaryOp::multiply, value, x.c(factor, x.fp), x.fp), b);
    };
    auto branch = [&](ir::NodeId predicate, ir::BlockId yes, ir::BlockId parent) {
        x.s({.kind = ir::StatementKind::if_,
             .operands = {predicate, ir::invalid_node, ir::invalid_node, ir::invalid_node},
             .body = yes},
            parent);
    };
    auto body = x.block(), i = x.n({.kind = ir::NodeKind::local, .type = x.u});
    ir::NodeId result = value;
    if (mode == 0) {
        auto skip = x.block();
        multiply(0x3f000000u, skip);
        add(1, skip);
        x.s({.kind = ir::StatementKind::continue_}, skip);
        branch(x.op(ir::BinaryOp::less, i, x.c(2), x.b), skip, body);
        multiply(0x3e800000u, body);
        add(10, body);
    } else if (mode == 1) {
        auto stop = x.block();
        x.write(0, x.cast(value, x.u), stop);
        x.write(1, count, stop);
        x.s({.kind = ir::StatementKind::return_}, stop);
        branch(x.op(ir::BinaryOp::equal, dynamic, zero, x.b), stop, body);
        multiply(0x3f000000u, body);
        add(1, body);
    } else if (mode == 2) {
        x.f.private_allocations.push_back({x.fp, 1, "continued_float"});
        x.s({.kind = ir::StatementKind::private_write,
             .operands = {zero, value, ir::invalid_node, ir::invalid_node},
             .index = 0});
        const auto read = x.n({.kind = ir::NodeKind::private_read,
                               .type = x.fp,
                               .operands = {zero, ir::invalid_node, ir::invalid_node, ir::invalid_node},
                               .index = 0});
        const auto saved = x.local(read, body);
        x.s({.kind = ir::StatementKind::private_write,
             .operands = {zero, x.op(ir::BinaryOp::multiply, saved, x.c(0x3f000000u, x.fp), x.fp), ir::invalid_node,
                          ir::invalid_node},
             .index = 0},
            body);
        auto skip = x.block();
        x.s({.kind = ir::StatementKind::continue_}, skip);
        branch(x.op(ir::BinaryOp::less, i, x.c(8), x.b), skip, body);
        add(1, body);
        result = read;
    } else if (mode == 3) {
        multiply(0x3f000000u, body);
        assign(remaining, x.op(ir::BinaryOp::subtract, remaining, one), body);
        auto skip = x.block();
        x.s({.kind = ir::StatementKind::continue_}, skip);
        branch(x.op(ir::BinaryOp::greater_equal, remaining, x.c(8), x.b), skip, body);
        add(1, body);
    } else if (mode == 4) {
        auto inner = x.block(), skip = x.block(), stop = x.block();
        auto j = x.n({.kind = ir::NodeKind::local, .type = x.u});
        x.s({.kind = ir::StatementKind::continue_}, skip);
        x.s({.kind = ir::StatementKind::break_}, stop);
        branch(x.op(ir::BinaryOp::equal, j, zero, x.b), skip, inner);
        branch(x.op(ir::BinaryOp::equal, j, x.c(2), x.b), stop, inner);
        add(1, inner);
        x.s({.kind = ir::StatementKind::for_, .operands = {j, zero, x.c(4), one}, .body = inner}, body);
        multiply(0x3f000000u, body);
        add(10, body);
    } else if (mode == 5) {
        multiply(0x3f000000u, body);
        add(1, body);
        auto stop = x.block();
        x.s({.kind = ir::StatementKind::break_}, stop);
        branch(x.op(ir::BinaryOp::equal, i, one, x.b), stop, body);
    } else if (mode == 6 || mode == 7) {
        auto stop = x.block();
        if (mode == 7) {
            const auto sentinel = x.c(123), slot = x.c(2);
            for (unsigned n = 0; n < 5000; ++n)
                x.s({.kind = ir::StatementKind::buffer_write,
                     .operands = {slot, sentinel, ir::invalid_node, ir::invalid_node},
                     .index = 2},
                    stop);
        }
        x.write(0, x.cast(value, x.u), stop);
        x.write(1, count, stop);
        x.s({.kind = ir::StatementKind::return_}, stop);
        // Valid but unreachable: an incorrect merge/continuation would fault.
        x.local(x.n({.kind = ir::NodeKind::buffer_read,
                     .type = x.u,
                     .operands = {x.c(999), ir::invalid_node, ir::invalid_node, ir::invalid_node},
                     .index = 1}),
                stop);
        branch(x.op(ir::BinaryOp::not_equal, dynamic, zero, x.b), stop, body);
        x.s({.kind = ir::StatementKind::break_}, body);
    }
    if (mode == 3)
        x.s({.kind = ir::StatementKind::while_,
             .operands = {x.op(ir::BinaryOp::greater, remaining, zero, x.b), ir::invalid_node, ir::invalid_node,
                          ir::invalid_node},
             .body = body});
    else if (mode >= 6)
        x.s({.kind = ir::StatementKind::loop, .body = body});
    else
        x.s({.kind = ir::StatementKind::for_,
             .operands = {i, zero,
                          mode == 5 ? dynamic
                                    : x.c(mode == 2   ? 16
                                          : mode == 4 ? 3
                                                      : 4),
                          one},
             .body = body});
    if (mode == 2 || mode == 3) result = x.op(ir::BinaryOp::multiply, result, x.c(0x7e800000u, x.fp), x.fp);
    x.write(0, x.cast(result, x.u));
    x.write(1, count);
    return x;
}
std::vector<std::uint32_t> execute_case(const Device &d, std::shared_ptr<const ir::Function> f, unsigned input) {
    auto table = get(d.create_buffer<std::uint32_t>(std::array{1u, 0x00800000u, 17u}));
    auto memory = get(d.create_buffer<std::uint32_t>(std::array{input}));
    auto output = d.create_buffer<std::uint32_t>(3);
    auto pipeline = get(d.implementation()->compile(f, {.optimize_ir = false}));
    detail::CommandList commands;
    commands.commands.push_back(
        detail::DispatchCommand{pipeline, {table.binding(), memory.binding(), output.binding()}, {1, 1, 1}, {1, 1, 1}});
    auto stream = get(d.implementation()->default_stream());
    get(get(detail::submit_commands(d.implementation(), stream, std::move(commands)))->wait());
    return get(output.download());
}
void run(Device &device, bool interpreter) {
    for (unsigned mode = 0; mode < (interpreter ? 8u : 7u); ++mode) {
        auto x = fixture(mode);
        get(ir::validate(x.f));
        auto original = std::make_shared<const ir::Function>(x.f);
        ir::OptimizationStatistics stats;
        ir::detail::StructuredDataflow flow(x.f, stats, {.immutable_buffers = facts});
        flow.run();
        literal_transfer::compact_only(x.f);
        get(ir::validate(x.f));
        auto direct = std::make_shared<const ir::Function>(std::move(x.f));
        auto prepared = get(ir::prepare_function(original, {.immutable_buffers = facts}));
        if (mode == 7) {
            auto exhausted = [](const auto &statistics) {
                return std::any_of(statistics.fallbacks.begin(), statistics.fallbacks.end(),
                                   [](const auto &f) { return f.reason == "floating-exposure-work-budget"; });
            };
            check(exhausted(stats) && exhausted(prepared.diagnostics.optimizations), "exit-arm budget did not exhaust");
        }
        for (auto input : {0u, 3u}) {
            auto raw = execute_case(device, original, input);
            check(raw == execute_case(device, direct, input), "direct exit transfer changed raw words");
            check(raw == execute_case(device, prepared.function, input), "full preparation changed raw words");
            const unsigned expected_count = mode == 0                ? 22
                                            : mode == 1              ? (input ? 4 : 0)
                                            : mode == 2 || mode == 3 ? 8
                                            : mode == 4              ? 33
                                            : mode == 5              ? (input ? 2 : 0)
                                                                     : 0;
            check(raw[1] == expected_count && raw[2] == 123, "exit/effect independent oracle differs");
            if (mode != 2 && mode != 3) {
                const unsigned expected_bits = mode == 0            ? 0x3e800000u
                                               : mode == 1 && input ? 0x3f800000u
                                               : mode == 4          ? 0x40000000u
                                               : mode == 5 && input ? 0x40800000u
                                                                    : 0x41800000u;
                check(raw[0] == expected_bits, "finite independent numeric oracle differs");
            }
        }
        std::cout << "precise_exit_mode=" << mode << " direct/full/raw/effects PASS\n";
    }
    // Induction is a scoped u32 local; neither post-loop use nor signed bounds
    // can become a contract relied on by the analysis.
    auto invalid = fixture(0);
    const auto &loop = *std::find_if(invalid.f.block(0).statements.begin(), invalid.f.block(0).statements.end(),
                                     [](const auto &s) { return s.kind == ir::StatementKind::for_; });
    auto induction = loop.operands[0];
    invalid.write(0, induction);
    check(!ir::validate(invalid.f), "post-loop induction scope unexpectedly accepted");
    invalid = fixture(0);
    for (const auto &s : invalid.f.block(0).statements)
        if (s.kind == ir::StatementKind::for_)
            for (auto id : s.operands) invalid.f.node(id).type = ir::type_of<std::int32_t>();
    check(!ir::validate(invalid.f), "signed for loop unexpectedly accepted");
}
} // namespace exit_transfer

namespace edge_counter {
using namespace nested_exposure;
F make(unsigned mode) {
    F x;
    auto zero = x.c(0), one = x.c(1), count = x.local(zero), steps = x.local(zero);
    auto bits = x.read(0, 1), dynamic = x.read(1, 0);
    auto value = x.local(
        x.op(ir::BinaryOp::multiply, x.cast(bits, x.fp), x.c(mode == 2 ? 0x40800000u : 0x43800000u, x.fp), x.fp));
    auto limit = x.local(x.c(mode == 1 || mode == 2 ? 9 : 4));
    auto body = x.block(), stop = x.block();
    auto assign = [&](ir::NodeId target, ir::NodeId source) {
        x.s({.kind = ir::StatementKind::assign_local, .operands = {target, source, ir::invalid_node, ir::invalid_node}},
            body);
    };
    auto saved = x.local(count, body);
    auto comparison = x.op(ir::BinaryOp::less, saved, limit, x.b);
    if (mode == 3)
        comparison =
            x.op(ir::BinaryOp::logical_and, comparison, x.op(ir::BinaryOp::not_equal, dynamic, zero, x.b), x.b);
    auto predicate = x.local(comparison, body);
    if (mode == 1 || mode == 2) assign(count, x.op(ir::BinaryOp::add, count, one));
    if (mode == 2) assign(limit, x.c(3));
    auto inverse = x.local(x.n({.kind = ir::NodeKind::unary,
                                .type = x.b,
                                .operands = {predicate, ir::invalid_node, ir::invalid_node, ir::invalid_node},
                                .unary = ir::UnaryOp::logical_not}),
                           body);
    x.s({.kind = ir::StatementKind::break_}, stop);
    x.s({.kind = ir::StatementKind::if_,
         .operands = {inverse, ir::invalid_node, ir::invalid_node, ir::invalid_node},
         .body = stop},
        body);
    if (mode == 1 || mode == 2)
        assign(value, x.op(ir::BinaryOp::multiply, value, x.c(0x3f000000u, x.fp), x.fp));
    else {
        // Observable writes keep the loop body substantial. The bounded
        // counter should converge inside the existing 4096-statement floor.
        auto slot = x.c(2), sentinel = x.c(123);
        for (unsigned i = 0; i < 600; ++i)
            x.s({.kind = ir::StatementKind::buffer_write,
                 .operands = {slot, sentinel, ir::invalid_node, ir::invalid_node},
                 .index = 2},
                body);
        assign(count, x.op(ir::BinaryOp::add, count, one));
    }
    if (mode == 1 || mode == 2) assign(steps, x.op(ir::BinaryOp::add, steps, one));
    x.s({.kind = ir::StatementKind::loop, .body = body});
    if (mode == 1 || mode == 2) value = x.op(ir::BinaryOp::multiply, value, x.c(0x7e800000u, x.fp), x.fp);
    x.write(0, x.cast(value, x.u));
    x.write(1, mode == 1 || mode == 2 ? steps : count);
    x.write(2, count);
    return x;
}
std::vector<std::uint32_t> execute_case(const Device &device, std::shared_ptr<const ir::Function> f, unsigned input) {
    auto table = get(device.create_buffer<std::uint32_t>(std::array{1u, 0x00800000u, 17u}));
    auto memory = get(device.create_buffer<std::uint32_t>(std::array{input}));
    auto output = device.create_buffer<std::uint32_t>(3);
    auto pipeline = get(device.implementation()->compile(f, {.optimize_ir = false}));
    detail::CommandList commands;
    commands.commands.push_back(
        detail::DispatchCommand{pipeline, {table.binding(), memory.binding(), output.binding()}, {1, 1, 1}, {1, 1, 1}});
    auto stream = get(device.implementation()->default_stream());
    get(get(detail::submit_commands(device.implementation(), stream, std::move(commands)))->wait());
    return get(output.download());
}
void run(Device &device, bool require_bounded_analysis) {
    for (unsigned mode = 0; mode < 4; ++mode) {
        auto x = make(mode);
        get(ir::validate(x.f));
        auto original = std::make_shared<const ir::Function>(x.f);
        ir::OptimizationStatistics stats;
        ir::detail::StructuredDataflow flow(x.f, stats, {.immutable_buffers = facts});
        flow.run();
        literal_transfer::compact_only(x.f);
        get(ir::validate(x.f));
        auto direct = std::make_shared<const ir::Function>(std::move(x.f));
        auto prepared = get(ir::prepare_function(original, {.immutable_buffers = facts}));
        auto exhausted = [](const auto &s) {
            return std::any_of(s.fallbacks.begin(), s.fallbacks.end(),
                               [](const auto &r) { return r.reason == "floating-exposure-work-budget"; });
        };
        if (require_bounded_analysis && mode == 0)
            check(!exhausted(stats) && !exhausted(prepared.diagnostics.optimizations),
                  "bounded counter replay exhausted work");
        for (unsigned input : {0u, 1u}) {
            auto raw = execute_case(device, original, input);
            check(raw == execute_case(device, direct, input), "snapshot edge changed direct raw output");
            check(raw == execute_case(device, prepared.function, input), "snapshot edge changed prepared raw output");
            const unsigned steps = mode == 1 ? 9 : mode == 2 ? 3 : mode == 3 && !input ? 0 : 4;
            check(raw[1] == steps && raw[2] == steps + (mode == 1 || mode == 2),
                  "independent loop count oracle failed");
        }
        std::cout << "edge_counter mode=" << mode << " direct_budget=" << exhausted(stats)
                  << " full_budget=" << exhausted(prepared.diagnostics.optimizations) << " outputs PASS\n";
    }
}
} // namespace edge_counter
namespace domain_storage {
using literal_transfer::check;
using literal_transfer::require;
void lifetime_kernel(Device &device) {
    constexpr unsigned count = 64, terms = 192;
    std::array<std::uint32_t, count> words;
    for (unsigned i = 0; i < count; ++i) words[i] = 0xfffffff0u + i * 13u;
    Kernel1D kernel = [=](BufferRead<std::uint32_t> table, BufferWrite<std::uint32_t> out) {
        const auto id = dispatch_id().x;
        const auto input = table.read(id);
        const auto saved = (input + 37u) % count;
        Var<std::uint32_t> total{0u};
        for (unsigned i = 0; i < terms; ++i) total.store(total.load() + (input + i * 17u) % count);
        if_else(saved < count, [&] { out.write(id * 2u, saved); }, [&] { out.write(id * 2u, 0xffffffffu); });
        out.write(id * 2u + 1u, total.load());
    };
    check(!kernel.build_error(), "domain lifetime recording failed");
    const std::array facts{ir::ImmutableBufferFacts{0, ir::type_of<std::uint32_t>(), count,
                                                    std::vector<std::uint32_t>(words.begin(), words.end())}};
    auto prepared = require(ir::prepare_function(kernel.ir_ptr(), {.immutable_buffers = facts}));
    check(prepared.diagnostics.optimizations.branches_removed > 0, "earlier domain lost after growth");
    auto input = require(device.create_buffer<std::uint32_t>(words));
    for (auto f : {kernel.ir_ptr(), prepared.function}) {
        auto output = device.create_buffer<std::uint32_t>(count * 2);
        auto pipeline = require(device.implementation()->compile(f, {.optimize_ir = false}));
        detail::CommandList commands;
        commands.commands.push_back(
            detail::DispatchCommand{pipeline, {input.binding(), output.binding()}, {count, 1, 1}, {1, 1, 1}});
        auto stream = require(device.implementation()->default_stream());
        require(require(detail::submit_commands(device.implementation(), stream, std::move(commands)))->wait());
        auto actual = require(output.download());
        for (unsigned i = 0; i < count; ++i) {
            std::uint32_t sum = 0;
            for (unsigned j = 0; j < terms; ++j) sum += (words[i] + j * 17u) % count;
            check(actual[2 * i] == (words[i] + 37u) % count && actual[2 * i + 1] == sum,
                  "domain lifetime independent unsigned arithmetic oracle failed");
        }
    }
    std::cout << "domain lifetime kernel and independent integer oracle passed\n";
}
void range_boundaries(Device &device) {
    const std::array<std::array<std::uint32_t, 2>, 3> ranges{{
        {0x5f7ffffeu, 0x5f7fffffu}, // Both squares remain finite, close to FLT_MAX.
        {0x5f7fffffu, 0x5f800000u}, // The second square overflows before multiplication by zero.
        {0x00800000u, 0x00800001u}  // Intermediate squares underflow on every backend.
    }};
    Kernel1D kernel = [](BufferRead<float> path, BufferWrite<float> out) {
        const auto id = dispatch_id().x;
        const auto x = path.read(id);
        out.write(id, runes::exp((x * x) * -0.f));
    };
    check(!kernel.build_error(), "range-boundary recording failed");
    for (unsigned mode = 0; mode < ranges.size(); ++mode) {
        const auto &words = ranges[mode];
        const std::array values{std::bit_cast<float>(words[0]), std::bit_cast<float>(words[1])};
        const std::array facts{ir::ImmutableBufferFacts{0, ir::type_of<float>(), 2, {words[0], words[1]}}};
        auto prepared = require(ir::prepare_function(kernel.ir_ptr(), {.immutable_buffers = facts}));
        auto exp_count =
            std::count_if(prepared.function->nodes.begin(), prepared.function->nodes.end(), [](const auto &n) {
                return n.kind == ir::NodeKind::intrinsic && n.intrinsic == ir::IntrinsicOp::exp;
            });
        if (mode == 0) check(exp_count == 0, "finite upper boundary lost the zero-exponent proof");
        if (mode == 1) check(exp_count != 0, "overflow boundary incorrectly folded zero times infinity");
        auto input = require(device.create_buffer<float>(values));
        for (auto f : {kernel.ir_ptr(), prepared.function}) {
            auto output = device.create_buffer<float>(2);
            auto pipeline = require(device.implementation()->compile(f, {.optimize_ir = false}));
            detail::CommandList commands;
            commands.commands.push_back(
                detail::DispatchCommand{pipeline, {input.binding(), output.binding()}, {2, 1, 1}, {1, 1, 1}});
            auto stream = require(device.implementation()->default_stream());
            require(require(detail::submit_commands(device.implementation(), stream, std::move(commands)))->wait());
            const auto actual = require(output.download());
            for (unsigned i = 0; i < actual.size(); ++i) {
                if (mode == 1 && i == 1)
                    check(std::isnan(actual[i]), "overflow exception state changed");
                else
                    check(std::bit_cast<std::uint32_t>(actual[i]) == 0x3f800000u,
                          "finite/underflow exp-zero result changed");
            }
        }
    }
    std::cout << "range boundary cost and independent exceptional-state oracle passed\n";
}
} // namespace domain_storage
namespace reaching_fact_storage {
using literal_transfer::check;
using literal_transfer::require;
void run(Device &device) {
    const std::array<std::uint32_t, 12> input_words{0,           0x80000000u, 0x3f800000u, 0xbf800000u,
                                                    0x40000000u, 0x501502f9u, 0x7f7fffffu, 0x7f800000u,
                                                    0xff800000u, 0x7fc00001u, 0x00800000u, 1u};
    std::array<float, input_words.size() * 3> values;
    for (unsigned i = 0; i < values.size(); ++i) values[i] = std::bit_cast<float>(input_words[i / 3]);
    const std::array kinds{0u, 1u, 0u};
    const auto infinity = std::numeric_limits<float>::infinity();
    const auto maximum = std::numeric_limits<float>::max();
    const std::array coefficients{float4{0.f, infinity, maximum, 4.f}, float4{maximum, 0.f, -infinity, 5.f},
                                  float4{-0.f, maximum, infinity, 6.f}};
    std::vector<std::uint32_t> words;
    for (const auto &row : coefficients)
        for (unsigned lane = 0; lane < 4; ++lane) words.push_back(std::bit_cast<std::uint32_t>(row[lane]));
    const std::array facts{ir::ImmutableBufferFacts{0, ir::type_of<std::uint32_t>(), 3, {0u, 1u, 0u}},
                           ir::ImmutableBufferFacts{1, ir::type_of<float4>(), 3, words}};
    auto tags = require(device.create_buffer<std::uint32_t>(kinds));
    auto table = require(device.create_buffer<float4>(coefficients));
    auto input = require(device.create_buffer<float>(values));
    for (bool different_index : {false, true}) {
        Kernel1D kernel = [=](BufferRead<std::uint32_t> kind, BufferRead<float4> column, BufferRead<float> dynamic,
                              BufferWrite<float> out) {
            const auto id = dispatch_id().x;
            Var<std::uint32_t> index{id % 3u};
            const auto saved_index = index.load();
            const auto coefficient = extract<0>(column.read(saved_index));
            index.store((index.load() + 1u) % 3u);
            const auto x = dynamic.read(id);
            Var<float> mutable_value{x};
            const auto saved = make_float4(mutable_value.load(), Float{1.f}, Float{0.f}, Float{-0.f});
            mutable_value.store(7.f);
            const auto denominator = runes::max(runes::abs(x), 1.f);
            // Recorded before the constraints: its pure definition must still
            // observe a later refinement of the same immutable snapshot.
            const auto reciprocal = 1.f / denominator;
            Var<float> result{-1.f};
            const auto tag_index = different_index ? index.load() : saved_index;
            if_else(
                kind.read(tag_index) == 0u,
                [&] {
                    if_else(denominator >= 1.f, [&] { result.store(runes::exp(-coefficient * reciprocal)); }, [] {});
                },
                [] {});
            out.write(id * 3u, result.load());
            out.write(id * 3u + 1u, extract<0>(saved));
            out.write(id * 3u + 2u, mutable_value.load());
        };
        check(!kernel.build_error(), "refinement snapshot recording failed");
        auto prepared = require(ir::prepare_function(kernel.ir_ptr(), {.immutable_buffers = facts}));
        const auto exponentials =
            std::count_if(prepared.function->nodes.begin(), prepared.function->nodes.end(), [](const auto &n) {
                return n.kind == ir::NodeKind::intrinsic && n.intrinsic == ir::IntrinsicOp::exp;
            });
        check(different_index ? exponentials > 0 : exponentials == 0,
              "reaching snapshot refinement lost a proof or correlated different indices");
        std::vector<float> reference;
        for (const auto &function : {kernel.ir_ptr(), prepared.function}) {
            auto output = device.create_buffer<float>(values.size() * 3);
            auto pipeline = require(device.implementation()->compile(function, {.optimize_ir = false}));
            detail::CommandList commands;
            commands.commands.push_back(
                detail::DispatchCommand{pipeline,
                                        {tags.binding(), table.binding(), input.binding(), output.binding()},
                                        {static_cast<unsigned>(values.size()), 1, 1},
                                        {1, 1, 1}});
            auto stream = require(device.implementation()->default_stream());
            require(require(detail::submit_commands(device.implementation(), stream, std::move(commands)))->wait());
            auto actual = require(output.download());
            for (unsigned i = 0; i < values.size(); ++i) {
                const auto old = values[i], saved = actual[i * 3 + 1];
                check((std::isnan(old) && std::isnan(saved)) ||
                          std::bit_cast<std::uint32_t>(old) == std::bit_cast<std::uint32_t>(saved),
                      "cached vector snapshot observed a later scalar store");
                check(actual[i * 3 + 2] == 7.f, "new scalar definition reused the old snapshot");
            }
            if (reference.empty())
                reference = actual;
            else
                for (unsigned i = 0; i < actual.size(); ++i)
                    check((std::isnan(reference[i]) && std::isnan(actual[i])) ||
                              std::bit_cast<std::uint32_t>(reference[i]) == std::bit_cast<std::uint32_t>(actual[i]),
                          "path-refined cached value differs from raw execution");
        }
        std::cout << "reaching facts different_index=" << different_index << " snapshot and exceptional-state PASS\n";
    }
}
} // namespace reaching_fact_storage
namespace bounded_loop_header {
using literal_transfer::check;
using literal_transfer::require;
struct Case {
    std::uint32_t begin, bound, step;
    bool inclusive;
};
Case parameters(unsigned mode) {
    const auto maximum = std::numeric_limits<std::uint32_t>::max();
    return {mode == 4                ? maximum - 2
            : mode == 5 || mode == 6 ? maximum - 1
                                     : 0,
            mode >= 4 && mode <= 6 ? maximum
            : mode == 7            ? 70u
                                   : 7u,
            mode == 1 || mode == 2 || mode == 5 ? 2u
            : mode == 14                        ? 0u
                                                : 1u,
            mode == 1 || mode == 2 || mode == 6};
}
std::array<std::uint32_t, 3> oracle(unsigned mode, std::uint32_t input) {
    const auto p = parameters(mode);
    std::uint32_t counter = p.begin, limit = p.bound, visits = 0, checksum = 0;
    for (;;) {
        const auto bound = mode == 12 ? p.bound : limit;
        bool active = p.inclusive ? counter <= bound : counter < bound;
        if (mode == 15) active &= input != 0;
        if (!active) break;
        ++visits;
        checksum += counter;
        if (visits >= (mode == 5 || mode == 6 || mode == 14 ? 12u : 100u)) break;
        if (mode == 10 && visits < 3) continue;
        if (mode == 11 && counter == input) break;
        if (mode == 8) --limit;
        if (mode == 12) limit = 0;
        if (mode == 9) ++counter;
        counter += p.step;
    }
    return {counter, visits, checksum};
}
void run(Device &device) {
    const std::array<std::uint32_t, 3> table_words{1u, 0x00800000u, 17u};
    const std::array<std::uint32_t, 6> input_words{0u, 1u, 2u, 3u, 5u, 11u};
    const std::array facts{ir::ImmutableBufferFacts{0, ir::type_of<std::uint32_t>(), 3, {1u, 0x00800000u, 17u}}};
    auto table = require(device.create_buffer<std::uint32_t>(table_words));
    auto input = require(device.create_buffer<std::uint32_t>(input_words));
    for (unsigned mode = 0; mode < 16; ++mode) {
        const auto p = parameters(mode);
        Kernel1D kernel = [=](BufferRead<std::uint32_t> constants, BufferRead<std::uint32_t> dynamic,
                              BufferWrite<std::uint32_t> output) {
            const auto id = dispatch_id().x;
            const auto value = dynamic.read(id);
            Var<std::uint32_t> counter{p.begin}, limit{p.bound}, visits{0u}, checksum{0u};
            const auto saved_limit = limit.load();
            Var<float> number{bitcast<float>(constants.read(1u)) * 256.f};
            loop_([&] {
                const auto bound = mode == 12 ? saved_limit : limit.load();
                const auto active = p.inclusive ? counter.load() <= bound : counter.load() < bound;
                if (mode == 2)
                    if_(bound < counter.load(), [&] { break_(); });
                else if (mode == 3)
                    if_(counter.load() >= bound, [&] { break_(); });
                else if (mode == 13)
                    if_(!(!(!active)), [&] { break_(); });
                else if (mode == 15)
                    if_(!(active & (value != 0u)), [&] { break_(); });
                else
                    if_(!active, [&] { break_(); });
                visits.store(visits.load() + 1u);
                checksum.store(checksum.load() + counter.load());
                number.store(number.load() * 0.5f);
                if_(visits.load() >= (mode == 5 || mode == 6 || mode == 14 ? 12u : 100u), [&] { break_(); });
                if (mode == 10) if_(visits.load() < 3u, [&] { continue_(); });
                if (mode == 11) if_(counter.load() == value, [&] { break_(); });
                if (mode == 8) limit.store(limit.load() - 1u);
                if (mode == 12) limit.store(0u);
                if (mode == 9) counter.store(counter.load() + 1u);
                counter.store(counter.load() + p.step);
            });
            output.write(id * 4u, counter.load());
            output.write(id * 4u + 1u, visits.load());
            output.write(id * 4u + 2u, checksum.load());
            output.write(id * 4u + 3u, bitcast<std::uint32_t>(number.load() * 0x1p126f));
        };
        check(!kernel.build_error(), "counter contract failed to record");
        auto prepared = require(ir::prepare_function(kernel.ir_ptr(), {.immutable_buffers = facts}));
        std::vector<std::uint32_t> reference;
        for (const auto &function : {kernel.ir_ptr(), prepared.function}) {
            auto output = device.create_buffer<std::uint32_t>(input_words.size() * 4);
            auto pipeline = require(device.implementation()->compile(function, {.optimize_ir = false}));
            detail::CommandList commands;
            commands.commands.push_back(detail::DispatchCommand{pipeline,
                                                                {table.binding(), input.binding(), output.binding()},
                                                                {static_cast<unsigned>(input_words.size()), 1, 1},
                                                                {1, 1, 1}});
            auto stream = require(device.implementation()->default_stream());
            require(require(detail::submit_commands(device.implementation(), stream, std::move(commands)))->wait());
            auto actual = require(output.download());
            for (unsigned i = 0; i < input_words.size(); ++i) {
                const auto expected = oracle(mode, input_words[i]);
                for (unsigned lane = 0; lane < 3; ++lane)
                    check(actual[i * 4 + lane] == expected[lane], "counter exit/continue/wrap oracle mismatch");
            }
            if (reference.empty())
                reference = actual;
            else
                check(actual == reference, "counter analysis changed a runtime or underflow snapshot");
        }
        std::cout << "counter_mode=" << mode << " raw/prepared/oracle/FP-bits PASS\n";
    }
}
void cost_contract(Device &device) {
    Kernel1D kernel = [](BufferRead<std::uint32_t> table, BufferWrite<std::uint32_t> output) {
        const auto number = bitcast<float>(table.read(1u));
        const UInt slot{2u}, sentinel{123u};
        Var<std::uint32_t> counter{0u};
        while_([&] { return counter.load() < 4u; },
               [&] {
                   // Reuse operand nodes: this tests statement work, not a large
                   // constant pool. Every write stays observable and ordered.
                   for (unsigned i = 0; i < 1100; ++i) output.write(slot, sentinel);
                   counter.store(counter.load() + 1u);
               });
        output.write(0u, counter.load());
        output.write(1u, bitcast<std::uint32_t>(runes::exp(number * 0.f)));
    };
    check(!kernel.build_error(), "bounded-counter cost fixture did not record");
    const std::array facts{ir::ImmutableBufferFacts{0, ir::type_of<std::uint32_t>(), 3, {1u, 0x00800000u, 17u}}};
    auto prepared = require(ir::prepare_function(kernel.ir_ptr(), {.immutable_buffers = facts}));
    const auto &fallbacks = prepared.diagnostics.optimizations.fallbacks;
    const bool budget = std::any_of(fallbacks.begin(), fallbacks.end(),
                                    [](const auto &item) { return item.reason == "floating-exposure-work-budget"; });
    const auto exponentials =
        std::count_if(prepared.function->nodes.begin(), prepared.function->nodes.end(), [](const auto &node) {
            return node.kind == ir::NodeKind::intrinsic && node.intrinsic == ir::IntrinsicOp::exp;
        });
    check(!budget && exponentials == 0, "bounded counter still consumes the entire analysis budget");
    auto table = require(device.create_buffer<std::uint32_t>(std::array{1u, 0x00800000u, 17u}));
    for (const auto &function : {kernel.ir_ptr(), prepared.function}) {
        auto output = device.create_buffer<std::uint32_t>(3);
        auto pipeline = require(device.implementation()->compile(function, {.optimize_ir = false}));
        detail::CommandList commands;
        commands.commands.push_back(
            detail::DispatchCommand{pipeline, {table.binding(), output.binding()}, {1, 1, 1}, {1, 1, 1}});
        auto stream = require(device.implementation()->default_stream());
        require(require(detail::submit_commands(device.implementation(), stream, std::move(commands)))->wait());
        check(require(output.download()) == std::vector<std::uint32_t>{4u, 0x3f800000u, 123u},
              "bounded counter cost proof changed writes or final values");
    }
    std::cout << "bounded_counter_cost budget=" << budget << " exp=" << exponentials << " raw/prepared/effects PASS\n";
}
} // namespace bounded_loop_header
namespace indexed_refinement {
using literal_transfer::check;
using literal_transfer::require;
void run(Device &device) {
    auto tags = require(device.create_buffer<unsigned>(std::array{0u, 1u, 0u}));
    auto rows = require(device.create_buffer<unsigned>(std::array{0u, 1u, 0u}));
    auto weights = require(device.create_buffer<float>(std::array{0.f, 2.f}));
    auto indices = require(device.create_buffer<unsigned>(std::array{0u, 1u, 2u, 2u, 1u, 0u}));
    auto input = require(device.create_buffer<float>(std::array{1.f, 2.f, 3.f, 4.f, 5.f, 6.f}));
    const std::array facts{ir::ImmutableBufferFacts{0, ir::type_of<unsigned>(), 3, {0u, 1u, 0u}},
                           ir::ImmutableBufferFacts{1, ir::type_of<unsigned>(), 3, {0u, 1u, 0u}},
                           ir::ImmutableBufferFacts{2, ir::type_of<float>(), 2, {0u, 0x40000000u}}};
    for (bool unrelated : {false, true}) {
        Kernel1D kernel = [=](BufferRead<unsigned> tags, BufferRead<unsigned> rows, BufferRead<float> weights,
                              BufferRead<unsigned> indices, BufferRead<float> input, BufferWrite<unsigned> out) {
            const auto id = dispatch_id().x;
            Var<unsigned> row = indices.read(id);
            const auto saved_row = row.load();
            const auto indirect = rows.read(saved_row);
            const auto coefficient = weights.read(indirect);
            row.store((row.load() + 1u) % 3u);
            const auto other = row.load();
            const auto denominator = runes::max(runes::abs(input.read(id)), 1.f);
            const auto reciprocal = 1.f / denominator;
            Var<float> result = -1.f;
            if_(tags.read(unrelated ? other : saved_row) == 0u,
                [&] { if_(denominator >= 1.f, [&] { result.store(runes::exp(-coefficient * reciprocal)); }); });
            out.write(id * 3u, bitcast<unsigned>(result.load()));
            out.write(id * 3u + 1u, saved_row);
            out.write(id * 3u + 2u, other);
        };
        check(!kernel.build_error(), "indirect constraint fixture recording failed");
        auto prepared = require(ir::prepare_function(kernel.ir_ptr(), {.immutable_buffers = facts}));
        const auto exponentials =
            std::count_if(prepared.function->nodes.begin(), prepared.function->nodes.end(), [](const auto &n) {
                return n.kind == ir::NodeKind::intrinsic && n.intrinsic == ir::IntrinsicOp::exp;
            });
        check(unrelated ? exponentials > 0 : exponentials == 0,
              "indirect row constraint was lost or applied to a different index");
        std::vector<unsigned> reference;
        for (const auto &function : {kernel.ir_ptr(), prepared.function}) {
            auto output = device.create_buffer<unsigned>(18);
            auto pipeline = require(device.implementation()->compile(function, {.optimize_ir = false}));
            detail::CommandList commands;
            commands.commands.push_back(detail::DispatchCommand{pipeline,
                                                                {tags.binding(), rows.binding(), weights.binding(),
                                                                 indices.binding(), input.binding(), output.binding()},
                                                                {6, 1, 1},
                                                                {1, 1, 1}});
            auto stream = require(device.implementation()->default_stream());
            require(require(detail::submit_commands(device.implementation(), stream, std::move(commands)))->wait());
            auto actual = require(output.download());
            const std::array expected_rows{0u, 1u, 2u, 2u, 1u, 0u};
            for (unsigned i = 0; i < 6; ++i) {
                check(actual[i * 3 + 1] == expected_rows[i] && actual[i * 3 + 2] == (expected_rows[i] + 1u) % 3u,
                      "saved/updated index evaluation time changed");
                if (!unrelated)
                    check(actual[i * 3] == (expected_rows[i] == 1u ? 0xbf800000u : 0x3f800000u),
                          "indirect all-zero branch oracle mismatch");
            }
            if (reference.empty())
                reference = actual;
            else
                check(reference == actual, "indirect row refinement changed same-backend floating bits");
        }
        std::cout << "indirect index unrelated=" << unrelated << " exp=" << exponentials << " PASS\n";
    }
}
} // namespace indexed_refinement
int main(int argc, char **argv) {
    try {
        auto result = tests::create_device(argc > 1 ? argv[1] : "");
        if (!result) throw std::runtime_error(result.error().describe());
        auto device = std::move(*result);
        literal_transfer::run(device);
        runtime_retention::run(device);
        nested_exposure::run(device);
        exit_transfer::run(device, argc <= 1 || std::string_view(argv[1]) == "--interpreter");
        edge_counter::run(device, true);
        domain_storage::lifetime_kernel(device);
        domain_storage::range_boundaries(device);
        reaching_fact_storage::run(device);
        indexed_refinement::run(device);
        bounded_loop_header::run(device);
        bounded_loop_header::cost_contract(device);
        std::cout << "structured dataflow control, retention, and exit contracts passed\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
