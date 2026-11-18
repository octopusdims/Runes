#include "../common/recording.hpp"
#include <runes/runtime/diagnostics.hpp>
#include "../common/artifact_snapshot.hpp"
#include <runes/ir/passes/pipeline.hpp>
#include <runes/ir/translators/ast2ir.hpp>
#ifdef RUNES_TEST_MSL
#include <runes/codegen/msl.hpp>
#endif
#include <runes/dsl.hpp>
#include <runes/backends/interpreter.hpp>
#include <runes/math.hpp>
#ifdef RUNES_TEST_SPIRV
#include <runes/codegen/spirv.hpp>
#include <runes/backends/vulkan.hpp>
#endif

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <stdexcept>

using namespace runes;
namespace {
void check(bool condition, const char *message) {
    if (!condition) throw std::runtime_error{message};
}
template <class T> T require(std::expected<T, Error> result) {
    if (!result) throw std::runtime_error{result.error().describe()};
    runes::tests::snapshot_result(*result);
    return std::move(*result);
}
void require(std::expected<void, Error> result) {
    if (!result) throw std::runtime_error{result.error().describe()};
}
struct Fixture {
    ir::Function f;
    Fixture() { f.blocks.push_back({.id = 0}); }
    ir::NodeId node(ir::Node n) {
        n.id = static_cast<ir::NodeId>(f.nodes.size());
        f.nodes.push_back(std::move(n));
        return f.nodes.back().id;
    }
    ir::NodeId constant(std::uint32_t value, runes::Type t = runes::type_of<std::uint32_t>()) {
        return node({.kind = ir::NodeKind::constant, .type = t, .immediate = {value}});
    }
    ir::NodeId binary(runes::BinaryOp op, ir::NodeId a, ir::NodeId b,
                      runes::Type type = runes::type_of<std::uint32_t>()) {
        return node({.kind = ir::NodeKind::binary,
                     .type = type,
                     .operands = {a, b, ir::invalid_node, ir::invalid_node},
                     .binary = op});
    }
    ir::NodeId local(ir::NodeId init, ir::BlockId block = 0) {
        const auto id = node({.kind = ir::NodeKind::local, .type = f.node(init).type});
        statement(
            {.kind = ir::StatementKind::declare_local, .operands = {id, init, ir::invalid_node, ir::invalid_node}},
            block);
        return id;
    }
    void statement(ir::Statement s, ir::BlockId block = 0) { f.block(block).statements.push_back(std::move(s)); }
    void write(ir::NodeId index, ir::NodeId value, std::uint32_t parameter = 0, ir::BlockId block = 0) {
        statement({.kind = ir::StatementKind::buffer_write,
                   .operands = {index, value, ir::invalid_node, ir::invalid_node},
                   .index = parameter},
                  block);
    }
};
std::size_t count_kind(const ir::Function &f, ir::NodeKind kind) {
    return std::count_if(f.nodes.begin(), f.nodes.end(), [&](const auto &n) { return n.kind == kind; });
}
std::size_t count_statement(const ir::Function &f, ir::StatementKind kind) {
    std::size_t result = 0;
    for (const auto &b : f.blocks)
        result +=
            std::count_if(b.statements.begin(), b.statements.end(), [&](const auto &s) { return s.kind == kind; });
    return result;
}

void folding_and_modes() {
    Fixture x;
    x.f.parameters.push_back(
        {"out", runes::ParameterKind::buffer, runes::type_of<std::uint32_t>(), runes::ResourceAccess::write});
    const auto zero = x.constant(0), one = x.constant(1), two = x.constant(2), max = x.constant(0xffffffffu),
               shift = x.constant(33);
    const auto wrapped = x.local(x.binary(runes::BinaryOp::add, max, two));
    const auto copy = x.local(wrapped);
    const auto shifted = x.binary(runes::BinaryOp::shift_left, copy, shift);
    const auto condition = x.binary(runes::BinaryOp::equal, wrapped, one, runes::type_of<bool>());
    x.f.blocks.push_back({.id = 1});
    x.f.blocks.push_back({.id = 2});
    x.write(zero, shifted, 0, 1);
    x.write(zero, max, 0, 2);
    x.statement({.kind = ir::StatementKind::if_,
                 .operands = {condition, ir::invalid_node, ir::invalid_node, ir::invalid_node},
                 .body = 1,
                 .else_body = 2});
    (void)x.local(x.binary(runes::BinaryOp::multiply, two, two));
    const auto source = std::make_shared<ir::Function>(x.f);
    auto off = require(ir::prepare_function(source, {.enabled = false}));
    auto on = require(ir::prepare_function(source));
    check(off.function == source && ir::stable_hash(*off.function) == ir::stable_hash(x.f),
          "disabled optimization changed expanded IR");
    check(on.diagnostics.optimizations.constants_folded >= 4 && on.diagnostics.optimizations.copies_propagated >= 2,
          "exact integer folding/copy propagation did not run");
    check(on.diagnostics.expanded.locals == 3 && on.diagnostics.optimized.locals == 0 &&
              on.diagnostics.optimizations.copy_candidates >= on.diagnostics.optimizations.copies_propagated,
          "local/copy-candidate diagnostics differ from the fixture");
    check(count_statement(*on.function, ir::StatementKind::if_) == 0 &&
              count_statement(*on.function, ir::StatementKind::buffer_write) == 1,
          "constant branch was not cleaned");
    const auto &write = on.function->block(0).statements.front();
    check(on.function->node(write.operands[1]).immediate[0] == 2,
          "u32 wrap/masked shift fold differs from IR contract");
    check(on.function->nodes.size() < source->nodes.size() && on.function->blocks.size() == 1,
          "dead values/blocks retained");
    check(ir::preparation_cache_hash(*on.function, true, false) !=
              ir::preparation_cache_hash(*on.function, false, false),
          "optimization mode absent from cache identity");
    check(ir::preparation_cache_hash(*on.function, true, false) != ir::preparation_cache_hash(*on.function, true, true),
          "fast-math mode absent from cache identity");
#ifdef RUNES_TEST_MSL
    require(codegen::compile_msl(*on.function));
#endif
#ifdef RUNES_TEST_SPIRV
    require(codegen::compile_spirv(*on.function));
#endif
}

void prune_before_flow_analysis() {
    Fixture x;
    const auto type = runes::type_of<std::uint32_t>();
    x.f.parameters.push_back({"in", runes::ParameterKind::buffer, type, runes::ResourceAccess::read});
    x.f.parameters.push_back({"out", runes::ParameterKind::buffer, type, runes::ResourceAccess::write});
    const auto zero = x.constant(0), one = x.constant(1);
    const auto no = x.binary(runes::BinaryOp::equal, zero, one, runes::type_of<bool>());
    x.f.blocks.push_back({.id = 1});
    // These reads have observable bounds effects when reachable. A false
    // branch can remove them before the table and loop analyses inspect them.
    for (unsigned i = 0; i < 1024; ++i)
        (void)x.local(x.node({.kind = ir::NodeKind::buffer_read,
                              .type = type,
                              .operands = {x.constant(i), ir::invalid_node, ir::invalid_node, ir::invalid_node},
                              .index = 0}),
                      1);
    x.statement({.kind = ir::StatementKind::if_,
                 .operands = {no, ir::invalid_node, ir::invalid_node, ir::invalid_node},
                 .body = 1});
    x.write(zero, x.constant(17), 1);
    const std::array facts{ir::ImmutableBufferFacts{0, type, 1, {3}}};
    const auto prepared =
        require(ir::prepare_function(std::make_shared<ir::Function>(x.f), {.immutable_buffers = facts}));
    const auto &passes = prepared.diagnostics.optimization_passes;
    const auto flow =
        std::find_if(passes.begin(), passes.end(), [](const auto &pass) { return pass.name == "structured-dataflow"; });
    check(flow != passes.end() && flow->before.blocks == 1 && flow->before.nodes < 10 && flow->before.statements == 1,
          "dataflow analyzed the statically unreachable read subtree");
    const auto &write = prepared.function->block(0).statements.front();
    check(write.kind == ir::StatementKind::buffer_write &&
              prepared.function->node(write.operands[1]).immediate[0] == 17 &&
              count_kind(*prepared.function, ir::NodeKind::buffer_read) == 0,
          "initial branch cleanup changed the reachable result");
}

void long_snapshot_chain() {
    Fixture x;
    const auto type = runes::type_of<std::uint32_t>();
    x.f.parameters.push_back({"out", runes::ParameterKind::buffer, type, runes::ResourceAccess::write});
    auto value = x.node({.kind = ir::NodeKind::dispatch_id, .type = type});
    const auto one = x.constant(1);
    constexpr unsigned depth = 32'768;
    for (unsigned i = 0; i < depth; ++i) value = x.local(x.binary(runes::BinaryOp::add, value, one));
    x.write(x.constant(0), value);

    for (bool reverse_ids : {false, true}) {
        auto source = std::make_shared<ir::Function>(x.f);
        // Node IDs need not follow declaration order in valid ordinary IR.
        if (reverse_ids) {
            const auto remap = [&](ir::NodeId id) {
                return id == ir::invalid_node ? id : static_cast<ir::NodeId>(source->nodes.size() - 1 - id);
            };
            std::reverse(source->nodes.begin(), source->nodes.end());
            for (auto &node : source->nodes) {
                node.id = remap(node.id);
                for (auto &operand : node.operands) operand = remap(operand);
            }
            for (auto &statement : source->block(0).statements)
                for (auto &operand : statement.operands) operand = remap(operand);
        }
        const auto prepared = require(ir::prepare_function(std::move(source)));
        check(prepared.diagnostics.optimized.locals == depth && prepared.diagnostics.optimized.statements == depth + 1,
              "long snapshot chain lost live declarations");
    }
}

void invalid_and_error_preservation() {
    Fixture x;
    const auto min = x.constant(0x80000000u, runes::type_of<std::int32_t>()),
               minus_one = x.constant(0xffffffffu, runes::type_of<std::int32_t>());
    (void)x.local(x.binary(runes::BinaryOp::divide, min, minus_one, runes::type_of<std::int32_t>()));
    const auto zero = x.constant(0), one = x.constant(1);
    (void)x.local(x.binary(runes::BinaryOp::modulo, one, zero));
    const auto nan = x.constant(0x7fc12345u, runes::type_of<float>());
    const auto cast = x.node({.kind = ir::NodeKind::cast,
                              .type = runes::type_of<std::uint32_t>(),
                              .operands = {nan, ir::invalid_node, ir::invalid_node, ir::invalid_node}});
    (void)x.local(cast);
    const auto on = require(ir::prepare_function(std::make_shared<ir::Function>(x.f)));
    check(count_kind(*on.function, ir::NodeKind::binary) == 2 && count_kind(*on.function, ir::NodeKind::cast) == 1,
          "optimizer suppressed potentially failing integer operations");
    auto invalid = x.f;
    invalid.nodes[0].id = 7;
    check(!ir::prepare_function(std::make_shared<ir::Function>(invalid)), "optimization hid invalid recorded node IDs");
    Fixture scope;
    scope.f.parameters.push_back(
        {"out", runes::ParameterKind::buffer, runes::type_of<std::uint32_t>(), runes::ResourceAccess::write});
    const auto no = scope.constant(0, runes::type_of<bool>()), index = scope.constant(0), value = scope.constant(3);
    scope.f.blocks.push_back({.id = 1});
    const auto escaped = scope.local(value, 1);
    scope.statement({.kind = ir::StatementKind::if_,
                     .operands = {no, ir::invalid_node, ir::invalid_node, ir::invalid_node},
                     .body = 1});
    scope.write(index, escaped);
    check(!ir::prepare_function(std::make_shared<ir::Function>(scope.f)),
          "constant cleanup hid a branch-local scope escape");
}

void exact_integer_conversions() {
    Fixture x;
    const auto u = runes::type_of<std::uint32_t>(), i = runes::type_of<std::int32_t>();
    x.f.parameters.push_back({"out", runes::ParameterKind::buffer, u, runes::ResourceAccess::write});
    const auto truth = x.constant(2, runes::type_of<bool>());
    const auto truth_word = x.node({.kind = ir::NodeKind::cast,
                                    .type = u,
                                    .operands = {truth, ir::invalid_node, ir::invalid_node, ir::invalid_node}});
    x.write(x.constant(0), truth_word);
    const auto negative = x.constant(std::bit_cast<std::uint32_t>(-7), i), three = x.constant(3, i);
    for (unsigned field = 1; field <= 2; ++field) {
        const auto value = x.binary(field == 1 ? runes::BinaryOp::divide : runes::BinaryOp::modulo, negative, three, i);
        const auto word = x.node({.kind = ir::NodeKind::bitcast,
                                  .type = u,
                                  .operands = {value, ir::invalid_node, ir::invalid_node, ir::invalid_node}});
        x.write(x.constant(field), word);
    }
    const auto prepared = require(ir::prepare_function(std::make_shared<ir::Function>(x.f)));
    const std::array expected{1u, std::bit_cast<std::uint32_t>(-2), std::bit_cast<std::uint32_t>(-1)};
    const auto &statements = prepared.function->block(0).statements;
    check(statements.size() == expected.size(), "integer conversion output contract changed");
    for (unsigned field = 0; field < expected.size(); ++field) {
        const auto &value = prepared.function->node(statements[field].operands[1]);
        check(value.kind == ir::NodeKind::constant && value.immediate[0] == expected[field],
              "bool normalization or signed div/rem fold changed exact word semantics");
    }
#ifdef RUNES_TEST_MSL
    require(codegen::compile_msl(*prepared.function));
#endif
#ifdef RUNES_TEST_SPIRV
    require(codegen::compile_spirv(*prepared.function));
#endif
}

ir::Function ordered_fixture() {
    Fixture x;
    const auto u = runes::type_of<std::uint32_t>();
    x.f.parameters = {{"memory", runes::ParameterKind::buffer, u, runes::ResourceAccess::read_write},
                      {"out", runes::ParameterKind::buffer, u, runes::ResourceAccess::write}};
    x.f.private_allocations.push_back({u, 1, "unchanged"});
    const auto id = x.node({.kind = ir::NodeKind::dispatch_id, .type = u});
    const auto zero = x.constant(0), one = x.constant(1), four = x.constant(4), six = x.constant(6);
    const auto base = x.binary(runes::BinaryOp::multiply, id, six);
    const auto read = x.node({.kind = ir::NodeKind::buffer_read,
                              .type = u,
                              .operands = {id, ir::invalid_node, ir::invalid_node, ir::invalid_node}});
    const auto old = x.local(read), copy = x.local(old);
    x.write(id, x.binary(runes::BinaryOp::add, old, one), 0);
    auto out = [&](unsigned channel, ir::NodeId value) {
        x.write(x.binary(runes::BinaryOp::add, base, x.constant(channel)), value, 1);
    };
    out(0, copy);
    const auto wrap = x.local(x.binary(runes::BinaryOp::add, x.constant(0xffffffffu), x.constant(2)));
    out(1, x.binary(runes::BinaryOp::shift_left, wrap, x.constant(33)));
    x.statement({.kind = ir::StatementKind::private_write,
                 .operands = {zero, x.constant(13), ir::invalid_node, ir::invalid_node}});
    const auto pr = x.node({.kind = ir::NodeKind::private_read,
                            .type = u,
                            .operands = {zero, ir::invalid_node, ir::invalid_node, ir::invalid_node}});
    const auto before = x.local(pr);
    x.statement({.kind = ir::StatementKind::private_write,
                 .operands = {zero, x.constant(29), ir::invalid_node, ir::invalid_node}});
    out(2, before);
    const auto atomic = x.node({.kind = ir::NodeKind::atomic_fetch_add,
                                .type = u,
                                .operands = {id, four, ir::invalid_node, ir::invalid_node}});
    x.statement({.kind = ir::StatementKind::expression,
                 .operands = {atomic, ir::invalid_node, ir::invalid_node, ir::invalid_node}});
    out(3, atomic);
    const auto a = x.constant(std::bit_cast<std::uint32_t>(.7f), runes::type_of<float>()),
               b = x.constant(std::bit_cast<std::uint32_t>(.2f), runes::type_of<float>());
    const auto fp = x.local(x.binary(runes::BinaryOp::add, a, b, runes::type_of<float>()));
    const auto bits = x.node({.kind = ir::NodeKind::bitcast,
                              .type = u,
                              .operands = {fp, ir::invalid_node, ir::invalid_node, ir::invalid_node}});
    out(4, bits);
    const auto mutable_value = x.local(one);
    x.statement({.kind = ir::StatementKind::assign_local,
                 .operands = {mutable_value, four, ir::invalid_node, ir::invalid_node}});
    out(5, mutable_value);
    return x.f;
}
void ordered_operations() {
    const auto source = ordered_fixture();
    const auto on = require(ir::prepare_function(std::make_shared<ir::Function>(source)));
    check(count_kind(*on.function, ir::NodeKind::buffer_read) == 1 &&
              count_kind(*on.function, ir::NodeKind::private_read) == 0 &&
              count_kind(*on.function, ir::NodeKind::atomic_fetch_add) == 1,
          "memory/effect operations were removed or duplicated");
    check(on.diagnostics.optimizations.private_reads_forwarded == 1, "known valid private read was not forwarded");
    check(count_statement(*on.function, ir::StatementKind::private_write) == 0 &&
              count_statement(*on.function, ir::StatementKind::assign_local) == 1,
          "private scalar replacement changed externally observed state writes");
    check(on.function->private_allocations.empty(), "constant-index private storage was not scalarized");
    check(std::count_if(on.function->nodes.begin(), on.function->nodes.end(),
                        [](const auto &n) {
                            return n.kind == ir::NodeKind::binary && n.type.scalar == runes::ScalarKind::f32;
                        }) == 1,
          "FP expression changed");
#ifdef RUNES_TEST_MSL
    require(codegen::compile_msl(*on.function));
#endif
#ifdef RUNES_TEST_SPIRV
    require(codegen::compile_spirv(*on.function));
#endif
}

void recorded_stages() {
    Fixture body;
    body.f.name = "increment";
    const auto formal = body.node({.kind = ir::NodeKind::local, .type = runes::type_of<std::uint32_t>()});
    const auto result = body.binary(runes::BinaryOp::add, formal, body.constant(1));
    body.statement({.kind = ir::StatementKind::expression});
    auto callee = std::make_shared<ast::Function>(runes::tests::ast_fixture(body.f));
    callee->blocks[0].statements[0].kind = ast::StatementKind::return_values;
    callee->callable = true;
    callee->formals = {{ast::PassingMode::value, runes::type_of<std::uint32_t>(), formal}};
    callee->return_types = {runes::type_of<std::uint32_t>()};
    callee->returns = {{.values = {result}}};
    Fixture entry;
    entry.f.name = "entry";
    entry.f.parameters.push_back(
        {"out", runes::ParameterKind::buffer, runes::type_of<std::uint32_t>(), runes::ResourceAccess::write});
    const auto input = entry.constant(7),
               output = entry.node({.kind = ir::NodeKind::local, .type = runes::type_of<std::uint32_t>()});
    entry.statement({.kind = ir::StatementKind::expression});
    entry.write(entry.constant(0), output);
    auto recorded = std::make_shared<ast::Function>(runes::tests::ast_fixture(entry.f));
    recorded->blocks[0].statements[0].kind = ast::StatementKind::call;
    const SourceLocation site{.file = "recorded-stage-test", .line = 77};
    recorded->calls = {
        {.callee = callee, .arguments = {{ast::PassingMode::value, input}}, .results = {output}, .location = site}};
    const auto expanded = require(ir::lower_entry(recorded));
    check(expanded.diagnostics.recorded.functions == 2 && expanded.diagnostics.expansion_sources.size() == 2,
          "recorded graph/source contributions missing");
    std::size_t nodes = 0, statements = 0;
    for (const auto &s : expanded.diagnostics.expansion_sources) {
        nodes += s.nodes;
        statements += s.statements;
    }
    check(nodes == expanded.function->nodes.size() && statements == ir::measure(*expanded.function).statements,
          "source expansion counters do not cover expanded IR");
    const auto optimized = require(ir::prepare_function(expanded.function));
    check(optimized.diagnostics.optimized.nodes < expanded.diagnostics.expanded.nodes,
          "expanded value formal could not be optimized");
    check(ir::dump_diagnostics(expanded.diagnostics).find("recorded-stage-test:77") != std::string::npos,
          "call source location absent from diagnostics");
    // Validation must precede expansion/optimization, even for a dead source branch.
    auto bad = std::make_shared<ast::Function>(*recorded);
    bad->calls[0].arguments.clear();
    check(!ir::lower_entry(bad), "recorded signature mismatch accepted");
}

#ifdef RUNES_TEST_VULKAN
void native_parity() {
    const CompilationDiagnostics unreported;
    check(!unreported.spirv_codegen_and_validation_ms && !unreported.native_pipeline_creation_ms &&
              !unreported.specialization_cache_hit,
          "unreported stages must not default to zero or cache miss");
    const auto device =
        require(vulkan::create_device({.validation = std::getenv("RUNES_VULKAN_VALIDATION") != nullptr}));
    const auto source = std::make_shared<ir::Function>(ordered_fixture());
    std::array<std::shared_ptr<rhi::PipelineImpl>, 2> pipelines;
    std::array<std::vector<std::uint32_t>, 2> output, memory;
    std::array<CompilationDiagnostics, 2> reports;
    for (unsigned variant = 0; variant < 2; ++variant) {
        pipelines[variant] = require(device.implementation()->compile(source, {.fast_math = false,
                                                                               .initial_threadgroup = {16, 1, 1},
                                                                               .optimize_ir = variant != 0,
                                                                               .diagnostics = &reports[variant]}));
        const auto &report = reports[variant];
        check(report.backend_cache_lookup && !report.backend_cache_hit && report.specialization_cache_hit == false &&
                  report.spirv_codegen_and_validation_ms && report.native_pipeline_creation_ms,
              "cold Vulkan compile lost separate codegen/native specialization timing");
        check(std::isfinite(*report.spirv_codegen_and_validation_ms) && *report.spirv_codegen_and_validation_ms >= 0. &&
                  std::isfinite(*report.native_pipeline_creation_ms) && *report.native_pipeline_creation_ms >= 0. &&
                  *report.spirv_codegen_and_validation_ms + *report.native_pipeline_creation_ms <=
                      report.backend_lowering_ms + 1e-6,
              "backend stage times are nonfinite or exceed their inclusive parent");
        std::cout << "Vulkan optimize=" << (variant != 0) << " nodes=" << report.preparation.expanded.nodes << "->"
                  << report.preparation.optimized.nodes << " locals=" << report.preparation.expanded.locals << "->"
                  << report.preparation.optimized.locals
                  << " copy_candidates=" << report.preparation.optimizations.copy_candidates
                  << " private_bytes=" << report.preparation.optimized.private_bytes
                  << " optimization_ms=" << report.preparation.optimization_ms
                  << " backend_ms=" << report.backend_lowering_ms << '\n';
        std::array<std::uint32_t, 16> initial;
        for (unsigned i = 0; i < 16; ++i) initial[i] = 0x80000000u + 103u * i;
        auto input = device.create_buffer<std::uint32_t>(16), result = device.create_buffer<std::uint32_t>(96);
        require(input.upload(std::span<const std::uint32_t>{initial}));
        rhi::CommandList commands;
        commands.commands.push_back(
            rhi::DispatchCommand{pipelines[variant], {input.binding(), result.binding()}, {16, 1, 1}, {16, 1, 1}});
        auto stream = require(device.implementation()->default_stream());
        require(require(rhi::submit_commands(device.implementation(), stream, std::move(commands)))->wait());
        output[variant] = require(result.download());
        memory[variant] = require(input.download());
        for (unsigned i = 0; i < 16; ++i) {
            check(output[variant][i * 6] == initial[i] && output[variant][i * 6 + 1] == 2 &&
                      output[variant][i * 6 + 2] == 13 && output[variant][i * 6 + 3] == initial[i] + 1 &&
                      output[variant][i * 6 + 5] == 4 && memory[variant][i] == initial[i] + 5,
                  "ordered snapshot/effect semantics differ from independent expected values");
        }
    }
    check(output[0] == output[1] && memory[0] == memory[1], "optimized/unoptimized Vulkan raw words differ");
    check(reports[1].preparation.optimized.nodes < reports[1].preparation.expanded.nodes,
          "native optimization did not reduce IR");
    CompilationDiagnostics hit;
    // Reuse a sink containing earlier completed-call timings. Device::compile
    // must clear it before reporting the cache hit, rather than retain them.
    hit.spirv_codegen_and_validation_ms = 13.;
    hit.native_pipeline_creation_ms = 17.;
    hit.specialization_cache_hit = false;
    const auto cached = require(device.implementation()->compile(
        source, {.fast_math = false, .initial_threadgroup = {16, 1, 1}, .optimize_ir = true, .diagnostics = &hit}));
    check(cached == pipelines[1] && hit.backend_cache_lookup && hit.backend_cache_hit,
          "optimization cache did not reuse pipeline");
    check(hit.specialization_cache_hit == true && !hit.spirv_codegen_and_validation_ms &&
              !hit.native_pipeline_creation_ms,
          "cache hit incorrectly reused historical compilation timing");
    // A shader-object hit can still require an unseen threadgroup variant.
    CompilationDiagnostics new_group;
    const auto specialized = require(device.implementation()->compile(
        source,
        {.fast_math = false, .initial_threadgroup = {8, 1, 1}, .optimize_ir = true, .diagnostics = &new_group}));
    check(specialized == pipelines[1] && new_group.backend_cache_hit && new_group.specialization_cache_hit == false &&
              !new_group.spirv_codegen_and_validation_ms && new_group.native_pipeline_creation_ms &&
              std::isfinite(*new_group.native_pipeline_creation_ms) && *new_group.native_pipeline_creation_ms >= 0. &&
              *new_group.native_pipeline_creation_ms <= new_group.backend_lowering_ms + 1e-6,
          "shader-cache hit with a new threadgroup did not report native-only creation");
    CompilationDiagnostics group_hit;
    const auto specialized_again = require(device.implementation()->compile(
        source,
        {.fast_math = false, .initial_threadgroup = {8, 1, 1}, .optimize_ir = true, .diagnostics = &group_hit}));
    check(specialized_again == pipelines[1] && group_hit.backend_cache_hit &&
              group_hit.specialization_cache_hit == true && !group_hit.spirv_codegen_and_validation_ms &&
              !group_hit.native_pipeline_creation_ms,
          "threadgroup cache hit reported native creation that did not execute");
    check(pipelines[0] != pipelines[1], "optimization cache modes aliased");
}
#endif

void unreferenced_block_operands_stay_unscanned() {
    const auto bad_operand = ir::NodeId{1'000'000u};
    const auto poison = [&](ir::StatementKind kind) {
        return ir::Statement{.kind = kind,
                             .operands = {bad_operand, ir::invalid_node, ir::invalid_node, ir::invalid_node}};
    };
    for (const auto entry : {runes::EntryKind::compute, runes::EntryKind::vertex, runes::EntryKind::fragment}) {
        ir::Function function;
        function.entry = entry;
        function.dimensions = entry == runes::EntryKind::compute ? 1u : 0u;
        function.blocks.push_back({.id = 0});
        function.blocks.push_back({.id = 1,
                                   .statements = {
                                       poison(ir::StatementKind::expression),
                                       poison(ir::StatementKind::declare_local),
                                       poison(ir::StatementKind::assign_local),
                                       poison(ir::StatementKind::for_),
                                       ir::Statement{.kind = ir::StatementKind::expression, .body = bad_operand},
                                       ir::Statement{.kind = ir::StatementKind::tile_dot, .index = bad_operand},
                                   }});
        require(ir::validate(function));
        const auto source = std::make_shared<ir::Function>(function);
        const auto disabled = require(ir::prepare_function(source, {.enabled = false}));
        check(disabled.function == source, "disabled optimization rewrote an unreferenced block");
        const auto enabled = require(ir::prepare_function(source, {.enabled = true}));
        check(enabled.function->blocks.size() == 1u && enabled.diagnostics.optimizations.dead_blocks_removed == 1u,
              "optimization kept an unreferenced block");
#ifdef RUNES_TEST_MSL
        // compile_msl is the compute text generator. Vertex and fragment use
        // the same IR preparation path, which is what drops the unreferenced block.
        if (entry == runes::EntryKind::compute) {
            require(codegen::compile_msl(*source));
            require(codegen::compile_msl(*enabled.function));
        }
#endif
#ifdef RUNES_TEST_SPIRV
        require(codegen::compile_spirv(*source, {.immutable_locals = false}));
        require(codegen::compile_spirv(*source, {.immutable_locals = true}));
        require(codegen::compile_spirv(*enabled.function, {.immutable_locals = true}));
#endif
        auto recorded = runes::tests::ast_fixture(*source);
        const auto recorded_result = ast::validate(recorded);
        check(!recorded_result && recorded_result.error().message.find("invalid node") != std::string::npos,
              "recorded validation skipped an unreferenced invalid operand");
    }

    ir::Function false_branch;
    false_branch.blocks.push_back({.id = 0});
    false_branch.nodes.push_back(
        {.id = 0, .kind = ir::NodeKind::constant, .type = runes::type_of<bool>(), .immediate = {0}});
    false_branch.blocks.push_back({.id = 1, .statements = {poison(ir::StatementKind::expression)}});
    false_branch.blocks[0].statements.push_back({.kind = ir::StatementKind::if_,
                                                 .operands = {0u, ir::invalid_node, ir::invalid_node, ir::invalid_node},
                                                 .else_body = 1});
    check(!ir::validate(false_branch), "constant-false branch hid an invalid operand");

    ir::Function after_return;
    after_return.blocks.push_back({.id = 0,
                                   .statements = {
                                       {.kind = ir::StatementKind::return_},
                                       poison(ir::StatementKind::expression),
                                   }});
    check(!ir::validate(after_return), "statement after return hid an invalid operand");

    ir::Function bad_node;
    bad_node.blocks.push_back({.id = 0});
    bad_node.nodes.push_back({.id = 0,
                              .kind = ir::NodeKind::constant,
                              .type = runes::type_of<std::uint32_t>(),
                              .operands = {bad_operand, ir::invalid_node, ir::invalid_node, ir::invalid_node}});
    check(!ir::validate(bad_node), "global node validation skipped an invalid operand");

    ir::Function propagation;
    propagation.parameters.push_back(
        {"out", runes::ParameterKind::buffer, runes::type_of<std::uint32_t>(), runes::ResourceAccess::write});
    propagation.blocks.push_back({.id = 0});
    propagation.nodes.push_back(
        {.id = 0, .kind = ir::NodeKind::constant, .type = runes::type_of<std::uint32_t>(), .immediate = {0}});
    propagation.nodes.push_back(
        {.id = 1, .kind = ir::NodeKind::constant, .type = runes::type_of<std::uint32_t>(), .immediate = {1}});
    propagation.nodes.push_back({.id = 2, .kind = ir::NodeKind::local, .type = runes::type_of<std::uint32_t>()});
    propagation.blocks[0].statements.push_back(
        {.kind = ir::StatementKind::declare_local, .operands = {2u, 1u, ir::invalid_node, ir::invalid_node}});
    propagation.blocks[0].statements.push_back(
        {.kind = ir::StatementKind::buffer_write, .operands = {0u, 2u, ir::invalid_node, ir::invalid_node}});
    propagation.blocks.push_back({.id = 1,
                                  .statements = {{.kind = ir::StatementKind::assign_local,
                                                  .operands = {2u, 1u, ir::invalid_node, ir::invalid_node}}}});
    require(ir::validate(propagation));
    const auto folded = require(ir::prepare_function(std::make_shared<ir::Function>(propagation)));
    check(folded.diagnostics.optimizations.copies_propagated >= 1u && folded.diagnostics.optimized.locals == 0u,
          "unreferenced assign suppressed copy propagation");

    auto device = interpreter::create_device();
    Kernel1D kernel = [] {};
    for (const bool optimize : {false, true}) {
        const auto shader = require(device.compile(kernel, {.optimize_ir = optimize}));
        CommandEncoder commands;
        require(commands.dispatch(shader(), 1u));
        require(require(device.submit(std::move(commands))).wait());
    }
}

void immutable_value_classes() {
    Kernel1D kernel = [](BufferRead<float4> coefficients, BufferRead<std::uint32_t> tags, BufferRead<float> cosines,
                         BufferWrite<float3> output) {
        const auto id = dispatch_id().x;
        const auto row = coefficients.read(id);
        Var<float3> weight = make_float3(extract<0>(row), extract<1>(row), extract<2>(row));
        Var<float> distance = extract<3>(row);
        Var<std::uint32_t> tag = tags.read(id);
        if_(tag.load() == 3u, [&] {
            const auto cosine = cosines.read(id);
            if_(cosine > 1e-8f, [&] {
                const auto path = distance.load() * (1.f / runes::max(cosine, 1e-6f));
                output.write(id, runes::exp(runes::scale(weight.load(), -path)));
            });
        });
    };
    check(!kernel.build_error(), "value-class fixture did not record");
    auto facts = [](const std::vector<float4> &values, const std::vector<std::uint32_t> &tags) {
        std::vector<ir::ImmutableBufferFacts> result{
            {.parameter_index = 0, .type = runes::type_of<float4>(), .count = values.size()},
            {.parameter_index = 1, .type = runes::type_of<std::uint32_t>(), .count = tags.size(), .words = tags}};
        for (const auto &row : values)
            for (unsigned lane = 0; lane < 4; ++lane)
                result[0].words.push_back(std::bit_cast<std::uint32_t>(row[lane]));
        return result;
    };
    auto exp_count = [](const ir::Function &f) {
        return std::count_if(f.nodes.begin(), f.nodes.end(), [](const auto &n) {
            return n.kind == ir::NodeKind::intrinsic && n.intrinsic == runes::IntrinsicOp::exp;
        });
    };
    const std::vector<std::uint32_t> tags{3, 3, 9};
    const std::vector<float4> zero{{0, 0, 0, 1}, {-0.f, 0, 0, 2}, {7, 8, 9, 1e30f}};
    auto table = facts(zero, tags);
    const auto folded =
        require(ir::prepare_function(runes::tests::executable_ptr(kernel), {.immutable_buffers = table}));
    check(exp_count(*folded.function) == 0, "same-index tag refinement did not eliminate zero exponent");
    check(count_kind(*folded.function, ir::NodeKind::buffer_read) == 3, "table folding removed bounds/effect anchors");
    auto mixed = zero;
    mixed[1] = {.1f, .2f, .3f, 2};
    table = facts(mixed, tags);
    const auto specialized =
        require(ir::prepare_function(runes::tests::executable_ptr(kernel), {.immutable_buffers = table}));
    check(specialized.diagnostics.optimizations.value_classes_specialized == 1,
          "mixed immutable value class did not receive a bounded guard");
    check(exp_count(*specialized.function) == 1, "mixed value class lost its generic expression");
    const auto generic = require(ir::prepare_function(
        runes::tests::executable_ptr(kernel), {.immutable_buffers = table, .max_specializations_per_region = 0}));
    check(generic.diagnostics.optimizations.value_classes_specialized == 0 && exp_count(*generic.function) == 1,
          "zero specialization budget did not preserve generic behavior");
    const auto no_growth = require(
        ir::prepare_function(runes::tests::executable_ptr(kernel), {.immutable_buffers = table, .max_added_nodes = 0}));
    check(no_growth.diagnostics.optimizations.value_classes_specialized == 0 && exp_count(*no_growth.function) == 1,
          "node growth budget was ignored");
    const auto no_statements = require(ir::prepare_function(runes::tests::executable_ptr(kernel),
                                                            {.immutable_buffers = table, .max_added_statements = 0}));
    check(no_statements.diagnostics.optimizations.value_classes_specialized == 0,
          "statement growth budget was ignored");
    const auto no_facts = require(ir::prepare_function(runes::tests::executable_ptr(kernel),
                                                       {.immutable_buffers = table, .immutable_fact_bytes = 0}));
    check(exp_count(*no_facts.function) == 1 && no_facts.diagnostics.optimizations.fact_bytes == 0,
          "immutable fact budget was ignored");
    auto unsafe = zero;
    unsafe[0][3] = std::numeric_limits<float>::max();
    unsafe[1][3] = unsafe[0][3];
    table = facts(unsafe, tags);
    const auto retained =
        require(ir::prepare_function(runes::tests::executable_ptr(kernel), {.immutable_buffers = table}));
    check(exp_count(*retained.function) == 1, "zero times potentially infinite path was folded");

    const auto device = interpreter::create_device();
    auto run = [&](const ir::PreparedFunction &prepared, const std::vector<float4> &rows, std::size_t extent = 3) {
        auto input = require(device.create_buffer<float4>(std::span<const float4>{rows}));
        auto kinds = require(device.create_buffer<std::uint32_t>(std::span<const std::uint32_t>{tags}));
        const std::array<float, 3> cosine{.4f, 1e-7f, 1.f};
        auto cosines = require(device.create_buffer<float>(std::span<const float>{cosine}));
        auto output = device.create_buffer<float3>(extent);
        auto pipeline = require(device.implementation()->compile(prepared.function, {.optimize_ir = false}));
        rhi::CommandList commands;
        commands.commands.push_back(
            rhi::DispatchCommand{pipeline,
                                 {input.binding(), kinds.binding(), cosines.binding(), output.binding()},
                                 {static_cast<std::uint32_t>(extent), 1, 1},
                                 {1, 1, 1}});
        auto stream = require(device.implementation()->default_stream());
        auto status = require(rhi::submit_commands(device.implementation(), stream, std::move(commands)))->wait();
        if (extent > rows.size()) {
            check(!status && status.error().code == ErrorCode::out_of_bounds,
                  "folded table lost invalid-index diagnostic");
            return std::vector<float3>{};
        }
        require(status);
        return require(output.download());
    };
    const auto expected = run(generic, mixed), actual = run(specialized, mixed);
    for (unsigned row = 0; row < actual.size(); ++row)
        for (unsigned lane = 0; lane < 3; ++lane)
            check(std::bit_cast<std::uint32_t>(actual[row][lane]) == std::bit_cast<std::uint32_t>(expected[row][lane]),
                  "guarded value class changed strict output words");
    (void)run(folded, zero, 4);
#ifdef RUNES_TEST_MSL
    require(codegen::compile_msl(*specialized.function));
#endif
#ifdef RUNES_TEST_SPIRV
    require(codegen::compile_spirv(*specialized.function));
#endif
}

void dataflow_snapshot_and_private_state() {
    Kernel1D kernel = [](BufferRead<std::uint32_t> condition, BufferWrite<std::uint32_t> output) {
        Var<std::uint32_t> current = 3u;
        const auto saved = current.load();
        current.store(7u);
        if_(condition.read(0u) != 0u, [&] { current.store(9u); });
        const auto before_loop = current.load();
        for_(3u, [&](UInt) { current.store(current.load() + 1u); });
        output.write(0u, saved);
        output.write(1u, before_loop);
        output.write(2u, current.load());
        Array<std::uint32_t, 2> scratch;
        scratch.write(0u, 17u);
        const auto old = scratch.read(0u);
        scratch.write(0u, 29u);
        if_(condition.read(0u) != 0u, [&] { scratch.write(0u, 40u); });
        output.write(3u, old);
        output.write(4u, scratch.read(0u));
        for_(3u, [&](UInt i) { scratch.write(0u, i); });
        output.write(5u, scratch.read(0u));
    };
    const auto device = interpreter::create_device();
    for (const auto branch : {0u, 1u})
        for (const bool optimize : {false, true}) {
            const std::array input{branch};
            auto condition = require(device.create_buffer<std::uint32_t>(std::span<const std::uint32_t>{input}));
            auto output = device.create_buffer<std::uint32_t>(6);
            const auto pipeline = require(device.compile(kernel, {.optimize_ir = optimize}));
            CommandEncoder commands;
            require(commands.dispatch(pipeline(condition, output), 1u));
            require(require(device.submit(std::move(commands))).wait());
            const auto actual = require(output.download());
            const std::vector<std::uint32_t> expected{3u,  branch ? 9u : 7u,   branch ? 12u : 10u,
                                                      17u, branch ? 40u : 29u, 2u};
            check(actual == expected, "dataflow confused statement snapshots, branch stores, or loop backedges");
        }
    Kernel1D repeated = [](BufferRead<std::uint32_t> input, BufferWrite<std::uint32_t> output) {
        const auto id = dispatch_id().x;
        const auto a = input.read(id), b = input.read(id);
        output.write(id, a + b);
    };
    const std::array facts{ir::ImmutableBufferFacts{
        .parameter_index = 0, .type = runes::type_of<std::uint32_t>(), .count = 3, .words = {1, 7, 13}}};
    const auto optimized =
        require(ir::prepare_function(runes::tests::executable_ptr(repeated), {.immutable_buffers = facts}));
    check(count_kind(*optimized.function, ir::NodeKind::buffer_read) == 1 &&
              optimized.diagnostics.optimizations.immutable_reads_reused >= 1,
          "dominated immutable duplicate read was not reused");
}

void immutable_integer_domains() {
    Kernel1D kernel = [](BufferRead<std::uint32_t> references, BufferRead<uint4> descriptors,
                         BufferRead<uint4> instructions, BufferWrite<std::uint32_t> output) {
        const auto id = dispatch_id().x;
        const auto descriptor = descriptors.read(references.read(id));
        if_((extract<3>(descriptor) & 1u) != 0u, [&] {
            for_(extract<1>(descriptor), [&](UInt i) {
                const auto opcode = extract<0>(instructions.read(extract<0>(descriptor) + i));
                if_else(opcode == 7u, [&] { output.write(id, 777u); }, [&] { output.write(id, opcode + 100u); });
            });
        });
    };
    const std::array facts{
        ir::ImmutableBufferFacts{
            .parameter_index = 0, .type = runes::type_of<std::uint32_t>(), .count = 2, .words = {1, 2}},
        ir::ImmutableBufferFacts{.parameter_index = 1,
                                 .type = runes::type_of<uint4>(),
                                 .count = 3,
                                 .words = {4, 2, 0, 0, 0, 1, 0, 1, 2, 2, 0, 1}},
        ir::ImmutableBufferFacts{.parameter_index = 2,
                                 .type = runes::type_of<uint4>(),
                                 .count = 6,
                                 .words = {1, 0, 0, 0, 3, 0, 0, 0, 3, 0, 0, 0, 1, 0, 0, 0, 7, 0, 0, 0, 7, 0, 0, 0}}};
    const auto prepared =
        require(ir::prepare_function(runes::tests::executable_ptr(kernel), {.immutable_buffers = facts}));
    check(count_statement(*prepared.function, ir::StatementKind::if_) == 0,
          "integer table indirection, bit masks, or bounded induction lost their finite domains");
    check(count_statement(*prepared.function, ir::StatementKind::for_) == 1,
          "bounded induction changed the dynamic loop's execution count");
    check(count_statement(*prepared.function, ir::StatementKind::buffer_write) == 1,
          "unreachable instruction tag retained its branch");
#ifdef RUNES_TEST_MSL
    require(codegen::compile_msl(*prepared.function));
#endif
#ifdef RUNES_TEST_SPIRV
    require(codegen::compile_spirv(*prepared.function));
#endif

    Kernel1D independent = [](BufferRead<float> coefficient, BufferRead<std::uint32_t> tags,
                              BufferWrite<float> output) {
        const auto id = dispatch_id().x;
        const auto other = (id + 1u) % 2u;
        const auto weight = coefficient.read(other);
        if_(tags.read(id) == 3u, [&] { output.write(id, runes::exp(-weight)); });
    };
    const std::array separate{
        ir::ImmutableBufferFacts{
            .parameter_index = 0, .type = runes::type_of<float>(), .count = 2, .words = {0, 0x3f800000u}},
        ir::ImmutableBufferFacts{
            .parameter_index = 1, .type = runes::type_of<std::uint32_t>(), .count = 2, .words = {3, 9}}};
    const auto retained =
        require(ir::prepare_function(runes::tests::executable_ptr(independent),
                                     {.immutable_buffers = separate, .max_specializations_per_region = 0}));
    check(std::count_if(retained.function->nodes.begin(), retained.function->nodes.end(),
                        [](const auto &n) {
                            return n.kind == ir::NodeKind::intrinsic && n.intrinsic == runes::IntrinsicOp::exp;
                        }) == 1,
          "path constraint correlated distinct immutable table indices");
}

void bounded_private_partial_evaluation() {
    Kernel1D kernel = [](BufferRead<std::uint32_t> input, BufferWrite<std::uint32_t> output) {
        Array<std::uint32_t, 4> scratch;
        for_(4u, [&](UInt i) { scratch.write(i, input.read(i) + i); });
        for_(4u, [&](UInt i) { output.write(i, scratch.read(i)); });
    };
    const auto prepared =
        require(ir::prepare_function(runes::tests::executable_ptr(kernel), {.max_growth_percent = 1000}));
    check(count_statement(*prepared.function, ir::StatementKind::for_) == 0 &&
              prepared.function->private_allocations.empty() &&
              count_kind(*prepared.function, ir::NodeKind::private_read) == 0,
          "bounded partial evaluation did not remove the static private VM storage");
    const auto bounded = require(
        ir::prepare_function(runes::tests::executable_ptr(kernel), {.max_added_nodes = 0, .max_added_statements = 0}));
    check(count_statement(*bounded.function, ir::StatementKind::for_) == 2 &&
              bounded.function->private_allocations.size() == 1,
          "zero growth budget did not retain generic loops and storage");
    const auto device = interpreter::create_device();
    const std::array<std::uint32_t, 4> source{19, 7, 23, 5};
    auto input = require(device.create_buffer<std::uint32_t>(std::span<const std::uint32_t>{source}));
    auto output = device.create_buffer<std::uint32_t>(4);
    auto pipeline = require(device.implementation()->compile(prepared.function, {.optimize_ir = false}));
    rhi::CommandList commands;
    commands.commands.push_back(
        rhi::DispatchCommand{pipeline, {input.binding(), output.binding()}, {1, 1, 1}, {1, 1, 1}});
    auto stream = require(device.implementation()->default_stream());
    require(require(rhi::submit_commands(device.implementation(), stream, std::move(commands)))->wait());
    check(require(output.download()) == std::vector<std::uint32_t>{19, 8, 25, 8},
          "unrolled private storage changed ordered writes and reads");

    Kernel1D invalid = [](BufferWrite<std::uint32_t> output) {
        Array<std::uint32_t, 1> values;
        values.write(1u, 17u);
        output.write(0u, values.read(0u));
    };
    const auto retained =
        require(ir::prepare_function(runes::tests::executable_ptr(invalid), {.max_growth_percent = 1000}));
    check(retained.function->private_allocations.size() == 1 &&
              count_statement(*retained.function, ir::StatementKind::private_write) == 1,
          "private scalar replacement suppressed an invalid-index write");
#ifdef RUNES_TEST_MSL
    require(codegen::compile_msl(*prepared.function));
#endif
#ifdef RUNES_TEST_SPIRV
    require(codegen::compile_spirv(*prepared.function));
#endif
}

void zero_trip_complex_bodies() {
    for (unsigned mode = 0; mode < 4; ++mode) {
        Fixture x;
        const auto type = runes::type_of<std::uint32_t>();
        x.f.parameters.push_back({"memory", runes::ParameterKind::buffer, type, runes::ResourceAccess::read_write});
        const auto zero = x.constant(0), one = x.constant(1), seven = x.constant(7);
        const auto induction = x.node({.kind = ir::NodeKind::local, .type = type});
        x.f.blocks.push_back({.id = 1});
        x.write(one, one, 0, 1);
        if (mode < 2)
            x.statement({.kind = mode ? ir::StatementKind::continue_ : ir::StatementKind::break_}, 1);
        else if (mode == 2) {
            const auto inner = x.node({.kind = ir::NodeKind::local, .type = type});
            x.f.blocks.push_back({.id = 2});
            x.write(one, one, 0, 2);
            x.statement({.kind = ir::StatementKind::for_, .operands = {inner, zero, one, one}, .body = 2}, 1);
        } else {
            const auto atomic = x.node({.kind = ir::NodeKind::atomic_fetch_add,
                                        .type = type,
                                        .operands = {one, one, ir::invalid_node, ir::invalid_node}});
            x.statement({.kind = ir::StatementKind::expression,
                         .operands = {atomic, ir::invalid_node, ir::invalid_node, ir::invalid_node}},
                        1);
        }
        x.statement({.kind = ir::StatementKind::for_, .operands = {induction, zero, zero, one}, .body = 1});
        x.write(zero, seven);
        const auto prepared = require(ir::prepare_function(std::make_shared<ir::Function>(x.f)));
        check(count_statement(*prepared.function, ir::StatementKind::for_) == 0 &&
                  count_statement(*prepared.function, ir::StatementKind::buffer_write) == 1 &&
                  count_kind(*prepared.function, ir::NodeKind::atomic_fetch_add) == 0,
              "a zero-trip loop retained an unreachable complex body");
    }
    for (const bool anchored : {false, true}) {
        Fixture x;
        const auto type = runes::type_of<std::uint32_t>();
        x.f.parameters.push_back({"input", runes::ParameterKind::buffer, type, runes::ResourceAccess::read});
        const auto zero = x.constant(0), one = x.constant(1);
        const auto read = x.node({.kind = ir::NodeKind::buffer_read,
                                  .type = type,
                                  .operands = {zero, ir::invalid_node, ir::invalid_node, ir::invalid_node}});
        const auto end = anchored ? x.local(read) : read;
        const auto induction = x.node({.kind = ir::NodeKind::local, .type = type});
        x.f.blocks.push_back({.id = 1});
        x.statement({.kind = ir::StatementKind::break_}, 1);
        x.statement({.kind = ir::StatementKind::for_, .operands = {induction, zero, end, one}, .body = 1});
        const std::array facts{ir::ImmutableBufferFacts{0u, type, 1, {0u}}};
        const auto prepared =
            require(ir::prepare_function(std::make_shared<ir::Function>(x.f), {.immutable_buffers = facts}));
        check(count_kind(*prepared.function, ir::NodeKind::buffer_read) == 1,
              "removing a zero-trip loop suppressed evaluation of its bound");
        check(count_statement(*prepared.function, ir::StatementKind::for_) == (anchored ? 0u : 1u),
              "zero-trip pruning reevaluated or discarded an unanchored memory bound");
    }
}

void unrolled_float_protection() {
    Fixture x;
    const auto f32 = runes::type_of<float>();
    x.f.parameters = {{"input", runes::ParameterKind::buffer, f32, runes::ResourceAccess::read},
                      {"out", runes::ParameterKind::buffer, f32, runes::ResourceAccess::write}};
    x.f.private_allocations.push_back({f32, 1, "value"});
    const auto zero = x.constant(0), one = x.constant(1);
    const auto induction = x.node({.kind = ir::NodeKind::local, .type = runes::type_of<std::uint32_t>()});
    x.f.blocks.push_back({.id = 1});
    const auto read = x.node({.kind = ir::NodeKind::buffer_read,
                              .type = f32,
                              .operands = {zero, ir::invalid_node, ir::invalid_node, ir::invalid_node}});
    const auto snapshot = x.local(read, 1);
    x.statement(
        {.kind = ir::StatementKind::private_write, .operands = {zero, snapshot, ir::invalid_node, ir::invalid_node}},
        1);
    x.statement({.kind = ir::StatementKind::for_, .operands = {induction, zero, one, one}, .body = 1});
    const auto stored = x.node({.kind = ir::NodeKind::private_read,
                                .type = f32,
                                .operands = {zero, ir::invalid_node, ir::invalid_node, ir::invalid_node}});
    const auto old = x.local(stored);
    const auto half = x.constant(std::bit_cast<std::uint32_t>(.5f), f32);
    const auto large = x.constant(std::bit_cast<std::uint32_t>(0x1p100f), f32);
    x.write(zero, x.binary(runes::BinaryOp::multiply, x.binary(runes::BinaryOp::multiply, old, half, f32), large, f32),
            1);
    const std::array facts{ir::ImmutableBufferFacts{0u, f32, 1, {0x00800000u}}};
    auto result = require(ir::prepare_function(std::make_shared<ir::Function>(x.f),
                                               {.immutable_buffers = facts, .max_growth_percent = 1000}));
    check(count_statement(*result.function, ir::StatementKind::for_) == 0, "fixture did not unroll");
    for (const auto &node : result.function->nodes)
        check(node.kind != ir::NodeKind::constant || node.type != f32 || node.immediate[0] != 0x00800000u,
              "unrolled local lost its floating exposure protection");
}

void protected_induction_unroll() {
    Fixture x;
    const auto f32 = runes::type_of<float>();
    const auto u32 = runes::type_of<std::uint32_t>();
    x.f.parameters = {{"bound", runes::ParameterKind::buffer, u32, runes::ResourceAccess::read},
                      {"out", runes::ParameterKind::buffer, f32, runes::ResourceAccess::write}};
    x.f.private_allocations.push_back({f32, 1, "value"});
    const auto zero = x.constant(0), one = x.constant(1);
    const auto bound_read = x.node({.kind = ir::NodeKind::buffer_read,
                                    .type = u32,
                                    .operands = {zero, ir::invalid_node, ir::invalid_node, ir::invalid_node}});
    const auto bound = x.local(bound_read);
    const auto induction = x.node({.kind = ir::NodeKind::local, .type = u32});
    x.f.blocks.push_back({.id = 1});
    const auto next = x.binary(runes::BinaryOp::add, induction, one);
    const auto converted = x.node({.kind = ir::NodeKind::cast,
                                   .type = f32,
                                   .operands = {next, ir::invalid_node, ir::invalid_node, ir::invalid_node}});
    const auto minimum = x.constant(0x00800000u, f32);
    const auto half = x.constant(std::bit_cast<std::uint32_t>(.5f), f32);
    const auto small =
        x.binary(runes::BinaryOp::multiply, x.binary(runes::BinaryOp::multiply, converted, minimum, f32), half, f32);
    x.statement(
        {.kind = ir::StatementKind::private_write, .operands = {zero, small, ir::invalid_node, ir::invalid_node}}, 1);
    x.statement({.kind = ir::StatementKind::for_, .operands = {induction, zero, bound, one}, .body = 1});
    // A dynamic read forces the existing preflight's complete private-write
    // origin closure, which includes the induction local through converted.
    const auto index = x.node({.kind = ir::NodeKind::dispatch_id, .type = u32});
    const auto stored = x.node({.kind = ir::NodeKind::private_read,
                                .type = f32,
                                .operands = {index, ir::invalid_node, ir::invalid_node, ir::invalid_node}});
    const auto old = x.local(stored);
    const auto large = x.constant(std::bit_cast<std::uint32_t>(0x1p100f), f32);
    x.write(zero, x.binary(runes::BinaryOp::multiply, old, large, f32), 1);
    const std::array facts{ir::ImmutableBufferFacts{0u, u32, 1, {1u}}};
    auto result = require(ir::prepare_function(std::make_shared<ir::Function>(x.f),
                                               {.immutable_buffers = facts, .max_growth_percent = 1000}));
    // Do not require a particular future repair: retaining this protected loop
    // is the current narrow fix; an alternative must keep its runtime value.
    check(count_statement(*result.function, ir::StatementKind::for_) != 0,
          "protected induction was replaced with a literal before floating use");
}

void unmodeled_float_conversion() {
    Fixture x;
    const auto f32 = runes::type_of<float>();
    const auto u32 = runes::type_of<std::uint32_t>();
    x.f.parameters = {{"bound", runes::ParameterKind::buffer, u32, runes::ResourceAccess::read},
                      {"out", runes::ParameterKind::buffer, f32, runes::ResourceAccess::write}};
    const auto zero = x.constant(0), one = x.constant(1);
    const auto bound_read = x.node({.kind = ir::NodeKind::buffer_read,
                                    .type = u32,
                                    .operands = {zero, ir::invalid_node, ir::invalid_node, ir::invalid_node}});
    const auto bound = x.local(bound_read);
    const auto induction = x.node({.kind = ir::NodeKind::local, .type = u32});
    x.f.blocks.push_back({.id = 1});
    // This immutable read keeps the existing bounded-unroll benefit predicate
    // true, so the fixture exercises the exposure guard rather than a no-op.
    const auto body_read = x.node({.kind = ir::NodeKind::buffer_read,
                                   .type = u32,
                                   .operands = {zero, ir::invalid_node, ir::invalid_node, ir::invalid_node}});
    const auto offset = x.local(body_read, 1);
    const auto next = x.binary(runes::BinaryOp::add, induction, offset);
    const auto converted = x.node({.kind = ir::NodeKind::cast,
                                   .type = f32,
                                   .operands = {next, ir::invalid_node, ir::invalid_node, ir::invalid_node}});
    const auto minimum = x.constant(0x00800000u, f32);
    const auto half = x.constant(std::bit_cast<std::uint32_t>(.5f), f32);
    const auto small =
        x.binary(runes::BinaryOp::multiply, x.binary(runes::BinaryOp::multiply, converted, minimum, f32), half, f32);
    const auto large = x.constant(std::bit_cast<std::uint32_t>(0x1p100f), f32);
    x.write(induction, x.binary(runes::BinaryOp::multiply, small, large, f32), 1, 1);
    x.statement({.kind = ir::StatementKind::for_, .operands = {induction, zero, bound, one}, .body = 1});
    const std::array facts{ir::ImmutableBufferFacts{0u, u32, 1, {1u}}};
    auto result = require(ir::prepare_function(std::make_shared<ir::Function>(x.f),
                                               {.immutable_buffers = facts, .max_growth_percent = 1000}));
    // Do not require a particular future repair: retaining this protected loop
    // is the current narrow fix; an alternative must keep its runtime value.
    check(count_statement(*result.function, ir::StatementKind::for_) != 0,
          "float-consuming induction without a private root was replaced with a literal");
}

void loop_backedge_fixed_points() {
    Kernel1D kernel = [](BufferRead<std::uint32_t> limit, BufferWrite<std::uint32_t> output) {
        Var<std::uint32_t> invariant = 7u, toggle = 0u, counter = 0u, result = 0u;
        for_(limit.read(0u), [&](UInt) {
            invariant.store(invariant.load() & 7u);
            toggle.store(toggle.load() ^ 1u);
            counter.store(counter.load() + 1u);
            if_(invariant.load() == 7u, [&] {
                if_(toggle.load() < 2u, [&] { if_(counter.load() == 2u, [&] { result.store(result.load() + 17u); }); });
            });
        });
        output.write(0u, invariant.load());
        output.write(1u, toggle.load());
        output.write(2u, counter.load());
        output.write(3u, result.load());
    };
    const auto prepared = require(ir::prepare_function(runes::tests::executable_ptr(kernel)));
    check(count_statement(*prepared.function, ir::StatementKind::for_) == 1 &&
              count_statement(*prepared.function, ir::StatementKind::if_) == 1,
          "loop fixed point lost stable constants or finite domains, or froze a changing backedge");
    check(std::any_of(prepared.diagnostics.optimizations.fallbacks.begin(),
                      prepared.diagnostics.optimizations.fallbacks.end(),
                      [](const auto &item) { return item.reason == "loop-fixed-point-widened"; }),
          "unbounded recurrence did not report bounded widening");
    const auto device = interpreter::create_device();
    for (const auto count : {0u, 1u, 2u, 37u}) {
        const std::array source{count};
        auto input = require(device.create_buffer<std::uint32_t>(std::span<const std::uint32_t>{source}));
        auto output = device.create_buffer<std::uint32_t>(4);
        auto pipeline = require(device.implementation()->compile(prepared.function, {.optimize_ir = false}));
        rhi::CommandList commands;
        commands.commands.push_back(
            rhi::DispatchCommand{pipeline, {input.binding(), output.binding()}, {1, 1, 1}, {1, 1, 1}});
        auto stream = require(device.implementation()->default_stream());
        require(require(rhi::submit_commands(device.implementation(), stream, std::move(commands)))->wait());
        check(require(output.download()) == std::vector<std::uint32_t>{7, count & 1u, count, count >= 2u ? 17u : 0u},
              "fixed-point propagation changed a zero-trip or mutated loop result");
    }
#ifdef RUNES_TEST_MSL
    require(codegen::compile_msl(*prepared.function));
#endif

    Kernel1D exits = [](BufferRead<std::uint32_t> limit, BufferWrite<std::uint32_t> output) {
        Var<std::uint32_t> counter = 0u, result = 5u;
        while_([&] { return counter.load() < limit.read(0u); },
               [&] {
                   counter.store(counter.load() + 1u);
                   if_(counter.load() == 2u, [&] {
                       result.store(91u);
                       break_();
                   });
                   result.store(5u);
               });
        output.write(0u, result.load());
        std::array<Var<std::uint32_t>, 18> delayed;
        for (auto &item : delayed) item.store(0u);
        for_(limit.read(0u), [&](UInt) {
            for (unsigned i = 17; i > 0; --i) delayed[i].store(delayed[i - 1].load());
            delayed[0].store(delayed[0].load() + 1u);
        });
        output.write(1u, delayed.back().load());
    };
    const auto retained = require(ir::prepare_function(runes::tests::executable_ptr(exits)));
    for (const auto count : {0u, 1u, 2u, 37u}) {
        const std::array source{count};
        auto input = require(device.create_buffer<std::uint32_t>(std::span<const std::uint32_t>{source}));
        auto output = device.create_buffer<std::uint32_t>(2);
        auto pipeline = require(device.implementation()->compile(retained.function, {.optimize_ir = false}));
        rhi::CommandList commands;
        commands.commands.push_back(
            rhi::DispatchCommand{pipeline, {input.binding(), output.binding()}, {1, 1, 1}, {1, 1, 1}});
        auto stream = require(device.implementation()->default_stream());
        require(require(rhi::submit_commands(device.implementation(), stream, std::move(commands)))->wait());
        check(require(output.download()) ==
                  std::vector<std::uint32_t>{count >= 2u ? 91u : 5u, count > 17u ? count - 17u : 0u},
              "loop widening missed an intermediate exit store or delayed recurrence dependence");
    }
}

void demanded_vector_components() {
    Kernel1D kernel = [](BufferRead<float4> input, BufferWrite<std::uint32_t> output) {
        const auto id = dispatch_id().x;
        const auto expensive = runes::exp(input.read(id));
        output.write(id, bitcast<std::uint32_t>(extract<0>(expensive)));
    };
    const auto prepared = require(ir::prepare_function(runes::tests::executable_ptr(kernel)));
    auto vector_exp = [](const auto &function) {
        return std::count_if(function.nodes.begin(), function.nodes.end(), [](const auto &node) {
            return node.kind == ir::NodeKind::intrinsic && node.intrinsic == runes::IntrinsicOp::exp &&
                   node.type.is_vector();
        });
    };
    check(vector_exp(*prepared.function) == 0, "unused vector transcendental components survived demand projection");
    const auto bounded = require(ir::prepare_function(runes::tests::executable_ptr(kernel), {.max_added_nodes = 0}));
    check(vector_exp(*bounded.function) == 1, "demand projection ignored the global growth budget");
    const auto device = interpreter::create_device();
    const std::array source{float4{-0.f, 1.f, 2.f, 3.f}, float4{.125f, 4.f, 5.f, 6.f},
                            float4{std::numeric_limits<float>::infinity(), -1.f, 0.f, 7.f},
                            float4{std::bit_cast<float>(0x7fc00021u), 2.f, 3.f, 4.f}};
    auto input = require(device.create_buffer<float4>(std::span<const float4>{source}));
    std::vector<std::uint32_t> reference;
    for (const auto &function : {runes::tests::executable_ptr(kernel), prepared.function}) {
        auto output = device.create_buffer<std::uint32_t>(source.size());
        auto pipeline = require(device.implementation()->compile(function, {.optimize_ir = false}));
        rhi::CommandList commands;
        commands.commands.push_back(rhi::DispatchCommand{pipeline,
                                                         {input.binding(), output.binding()},
                                                         {static_cast<std::uint32_t>(source.size()), 1, 1},
                                                         {1, 1, 1}});
        auto stream = require(device.implementation()->default_stream());
        require(require(rhi::submit_commands(device.implementation(), stream, std::move(commands)))->wait());
        const auto actual = require(output.download());
        if (reference.empty())
            reference = actual;
        else
            check(actual == reference, "demanded component changed strict floating-point words");
    }
    Kernel1D invalid = [](BufferRead<float> input, BufferWrite<float> output) {
        const auto vector = make_float4(input.read(0u), input.read(9u), 1.f, 2.f);
        output.write(0u, extract<0>(runes::exp(vector)));
    };
    const auto retained = require(ir::prepare_function(runes::tests::executable_ptr(invalid)));
    check(count_kind(*retained.function, ir::NodeKind::buffer_read) == 2,
          "unused component projection removed a potentially failing input snapshot");
#ifdef RUNES_TEST_MSL
    require(codegen::compile_msl(*prepared.function));
#endif
}

void subnormal_fact_contracts() {
    const auto tiny = std::numeric_limits<float>::denorm_min();
    const auto normal = std::numeric_limits<float>::min();
    const auto large = std::ldexp(1.f, 100);
    Kernel1D vector = [large](BufferRead<float4> input, BufferWrite<uint4> output) {
        const auto row = input.read(dispatch_id().x);
        output.write(0u, bitcast<uint4>(runes::scale(row, 1e30f)));
        output.write(1u, bitcast<uint4>(runes::scale(row, large)));
        output.write(2u, bitcast<uint4>(runes::scale(runes::scale(row, .5f), large)));
        const auto denominator = extract<2>(row) * .5f;
        const auto exception = runes::exp(0.f * (1.f / denominator));
        output.write(3u, make_uint4(bitcast<std::uint32_t>(exception), 0u, 0u, 0u));
        if_else(
            extract<0>(row) > 0.f, [&] { output.write(4u, dsl::make_uint4(1u, 1u, 1u, 1u)); },
            [&] { output.write(4u, dsl::make_uint4(2u, 2u, 2u, 2u)); });
        output.write(5u, make_uint4(bitcast<std::uint32_t>(extract<3>(row) * 8.f), 0u, 0u, 0u));
    };
    const std::array rows{float4{tiny, -tiny, normal, 1.f}};
    ir::ImmutableBufferFacts fact{.parameter_index = 0, .type = runes::type_of<float4>(), .count = rows.size()};
    for (unsigned lane = 0; lane < 4; ++lane) fact.words.push_back(std::bit_cast<std::uint32_t>(rows[0][lane]));
    const std::array facts{fact};
    const auto expanded =
        require(ir::lower_entry(vector.ast_ptr(), {.specialize_calls = true, .immutable_buffers = facts}));
    const auto prepared = require(ir::prepare_function(expanded.function, {.immutable_buffers = facts}));
    auto count_if = [](const ir::Function &function) {
        std::size_t count{};
        for (const auto &block : function.blocks)
            for (const auto &statement : block.statements) count += statement.kind == ir::StatementKind::if_;
        return count;
    };
    check(count_if(*expanded.function) == 1 && count_if(*prepared.function) == 1,
          "subnormal table comparison selected a host-only branch");
    check(std::any_of(prepared.function->nodes.begin(), prepared.function->nodes.end(),
                      [](const auto &node) {
                          return node.kind == ir::NodeKind::intrinsic && node.intrinsic == runes::IntrinsicOp::exp;
                      }),
          "subnormal intermediate incorrectly proved a finite reciprocal and zero exponent");
    check(std::any_of(prepared.function->nodes.begin(), prepared.function->nodes.end(),
                      [](const auto &node) {
                          return node.kind == ir::NodeKind::binary && node.binary == runes::BinaryOp::multiply &&
                                 node.type.is_vector();
                      }),
          "cross-lane subnormal arithmetic was replaced with host results");
    check(std::none_of(prepared.function->nodes.begin(), prepared.function->nodes.end(),
                       [](const auto &node) {
                           return node.kind == ir::NodeKind::constant && node.type.scalar == runes::ScalarKind::f32 &&
                                  std::find(node.immediate.begin(), node.immediate.begin() + node.type.lanes,
                                            0x00800000u) != node.immediate.begin() + node.type.lanes;
                       }),
          "immutable normal-minimum escaped as a literal upstream of an underflowing operation");
    check(std::any_of(prepared.function->nodes.begin(), prepared.function->nodes.end(),
                      [](const auto &node) {
                          return node.kind == ir::NodeKind::constant && node.type.scalar == runes::ScalarKind::u32 &&
                                 node.immediate[0] == std::bit_cast<std::uint32_t>(8.f);
                      }),
          "a safe normal-valued lane lost exact constant folding");

    Kernel1D transitive = [normal, large](BufferRead<float> input, BufferRead<std::uint32_t> condition,
                                          BufferWrite<float> output) {
        const auto value = input.read(0u);
        const auto normal_product = value * normal;
        output.write(0u, (normal_product * .125f) * large);
        Var<float> selected{normal_product};
        if_(condition.read(0u) != 0u, [&] { selected.store(normal_product * 2.f); });
        output.write(1u, (selected.load() * .0625f) * large);
        output.write(2u, value * 2.f);
    };
    const std::array transitive_facts{
        ir::ImmutableBufferFacts{0u, runes::type_of<float>(), 1, {std::bit_cast<std::uint32_t>(4.f)}}};
    const auto transitive_prepared = require(
        ir::prepare_function(runes::tests::executable_ptr(transitive), {.immutable_buffers = transitive_facts}));
    check(std::none_of(transitive_prepared.function->nodes.begin(), transitive_prepared.function->nodes.end(),
                       [](const auto &node) {
                           return node.kind == ir::NodeKind::constant && node.type == runes::type_of<float>() &&
                                  (node.immediate[0] == std::bit_cast<std::uint32_t>(4.f) ||
                                   node.immediate[0] == 0x01800000u || node.immediate[0] == 0x02000000u);
                       }),
          "an earlier normal result became static across a later underflow or branch merge");
    check(std::any_of(transitive_prepared.function->nodes.begin(), transitive_prepared.function->nodes.end(),
                      [](const auto &node) {
                          return node.kind == ir::NodeKind::constant && node.type == runes::type_of<float>() &&
                                 node.immediate[0] == std::bit_cast<std::uint32_t>(8.f);
                      }),
          "retaining an underflowing use prevented an independent safe normal result from folding");

    Kernel1D private_storage = [large](BufferRead<float> input, BufferRead<std::uint32_t> condition,
                                       BufferWrite<float> output) {
        const auto value = input.read(0u);
        Array<float, 2> scratch;
        scratch.write(0u, value);
        if_(condition.read(0u) != 0u, [&] { scratch.write(0u, value * 2.f); });
        output.write(0u, (scratch.read(0u) * .25f) * large);
        for_(2u, [&](UInt i) { scratch.write(i, value); });
        output.write(1u, (scratch.read(1u) * .5f) * large);
    };
    const std::array private_facts{ir::ImmutableBufferFacts{0u, runes::type_of<float>(), 1, {0x00800000u}}};
    const auto private_prepared = require(
        ir::prepare_function(runes::tests::executable_ptr(private_storage), {.immutable_buffers = private_facts}));
    check(std::none_of(private_prepared.function->nodes.begin(), private_prepared.function->nodes.end(),
                       [](const auto &node) {
                           return node.kind == ir::NodeKind::constant && node.type == runes::type_of<float>() &&
                                  (node.immediate[0] == 0x00800000u || node.immediate[0] == 0x01000000u);
                       }),
          "private forwarding, branch merge, or bounded unroll exposed a constant upstream of underflow");

    Callable<float(float)> normal_stage = [normal](Float value) { return value * normal; };
    Callable<void(float &, float)> underflow_stage = [](Var<float> &target, Float value) {
        target.store(value * .125f);
    };
    Kernel1D calls_and_loop = [normal_stage, underflow_stage, large](BufferRead<float> input,
                                                                     BufferWrite<float> output) {
        const auto value = input.read(0u);
        Var<float> via_reference{0.f};
        underflow_stage(via_reference, normal_stage(value));
        output.write(0u, via_reference.load() * large);
        Var<float> recurrence{value};
        for_(140u, [&](UInt) { recurrence.store(recurrence.load() * .5f); });
        output.write(1u, recurrence.load() * large);
    };
    const auto calls_expanded = require(
        ir::lower_entry(calls_and_loop.ast_ptr(), {.specialize_calls = true, .immutable_buffers = transitive_facts}));
    const auto calls_prepared =
        require(ir::prepare_function(calls_expanded.function, {.immutable_buffers = transitive_facts}));
    check(std::none_of(calls_prepared.function->nodes.begin(), calls_prepared.function->nodes.end(),
                       [](const auto &node) {
                           return node.kind == ir::NodeKind::constant && node.type == runes::type_of<float>() &&
                                  (node.immediate[0] == std::bit_cast<std::uint32_t>(4.f) ||
                                   node.immediate[0] == 0x01800000u);
                       }),
          "call-result, reference assignment, or widened recurrence exposed an unsafe floating literal");

    Kernel1D explicit_constant = [tiny, large](BufferWrite<float> output) {
        output.write(0u, def(tiny) * large);
        output.write(1u, def(std::numeric_limits<float>::min()) * .5f);
    };
    const auto explicit_prepared = require(ir::prepare_function(runes::tests::executable_ptr(explicit_constant)));
    check(std::count_if(explicit_prepared.function->nodes.begin(), explicit_prepared.function->nodes.end(),
                        [](const auto &node) {
                            return node.kind == ir::NodeKind::binary && node.binary == runes::BinaryOp::multiply;
                        }) == 2,
          "shared pass folded a subnormal arithmetic input or output");
    check(std::any_of(explicit_prepared.function->nodes.begin(), explicit_prepared.function->nodes.end(),
                      [](const auto &node) {
                          return node.kind == ir::NodeKind::constant && node.type == runes::type_of<float>() &&
                                 node.immediate[0] == 1u;
                      }),
          "explicit recorded subnormal constant was changed");

    Kernel1D correlated = [](BufferRead<float> input, BufferRead<std::uint32_t> tags,
                             BufferWrite<std::uint32_t> output) {
        const auto id = dispatch_id().x;
        const auto value = input.read(id);
        const auto tag = tags.read(id);
        if_(value == 0.f, [&] { if_else(tag == 42u, [&] { output.write(id, 42u); }, [&] { output.write(id, 7u); }); });
    };
    const std::array correlated_facts{ir::ImmutableBufferFacts{0u, runes::type_of<float>(), 2, {0u, 1u}},
                                      ir::ImmutableBufferFacts{1u, runes::type_of<std::uint32_t>(), 2, {7u, 42u}}};
    const auto correlated_prepared = require(
        ir::prepare_function(runes::tests::executable_ptr(correlated), {.immutable_buffers = correlated_facts}));
    check(count_if(*correlated_prepared.function) == 2,
          "table row refinement excluded a subnormal which may compare equal to zero");
    Kernel1D guarded = [](BufferRead<float> input, BufferWrite<float> output) {
        const auto id = dispatch_id().x;
        output.write(id, runes::exp(input.read(id) * 1e30f));
    };
    const std::array guarded_facts{correlated_facts[0]};
    const auto guard =
        require(ir::prepare_function(runes::tests::executable_ptr(guarded), {.immutable_buffers = guarded_facts}));
    check(guard.diagnostics.optimizations.value_classes_specialized == 0,
          "value-class guard assumed a subnormal cannot compare equal to zero");
#ifdef RUNES_TEST_MSL
    require(codegen::compile_msl(*prepared.function));
#endif
#ifdef RUNES_TEST_SPIRV
    require(codegen::compile_spirv(*prepared.function));
#endif
}

void protected_budget_runtime_reuse() {
    Fixture x;
    const auto fp = runes::type_of<float>();
    x.f.parameters.push_back({"in", runes::ParameterKind::buffer, fp, runes::ResourceAccess::read});
    x.f.parameters.push_back({"out", runes::ParameterKind::buffer, fp, runes::ResourceAccess::write});
    const auto zero = x.constant(0);
    const auto half = x.constant(std::bit_cast<unsigned>(.5f), fp);
    const auto scale = x.constant(std::bit_cast<unsigned>(0x1p100f), fp);
    ir::NodeId first_source = ir::invalid_node;
    for (unsigned i = 0; i < 2; ++i) {
        const auto source = x.local(x.node({.kind = ir::NodeKind::buffer_read,
                                            .type = fp,
                                            .operands = {zero, ir::invalid_node, ir::invalid_node, ir::invalid_node},
                                            .index = 0}));
        if (!i) first_source = source;
        const auto product = x.local(x.binary(runes::BinaryOp::multiply, source, half, fp));
        x.write(x.constant(i), x.binary(runes::BinaryOp::multiply, product, scale, fp), 1);
    }
    x.f.private_allocations.push_back({fp, 1, "merged"});
    const auto second_source =
        x.local(x.node({.kind = ir::NodeKind::buffer_read,
                        .type = fp,
                        .operands = {x.constant(1), ir::invalid_node, ir::invalid_node, ir::invalid_node},
                        .index = 0}));
    const auto lane = x.node({.kind = ir::NodeKind::dispatch_id, .type = runes::type_of<std::uint32_t>()});
    const auto condition = x.binary(runes::BinaryOp::equal, lane, zero, runes::type_of<bool>());
    x.f.blocks.push_back({.id = 1});
    x.f.blocks.push_back({.id = 2});
    x.statement({.kind = ir::StatementKind::private_write,
                 .operands = {zero, first_source, ir::invalid_node, ir::invalid_node}},
                1);
    x.statement({.kind = ir::StatementKind::private_write,
                 .operands = {zero, second_source, ir::invalid_node, ir::invalid_node}},
                2);
    x.statement({.kind = ir::StatementKind::if_,
                 .operands = {condition, ir::invalid_node, ir::invalid_node, ir::invalid_node},
                 .body = 1,
                 .else_body = 2});
    const auto merged = x.local(x.node({.kind = ir::NodeKind::private_read,
                                        .type = fp,
                                        .operands = {zero, ir::invalid_node, ir::invalid_node, ir::invalid_node}}));
    x.write(x.constant(2),
            x.binary(runes::BinaryOp::multiply, x.binary(runes::BinaryOp::multiply, merged, half, fp), scale, fp), 1);
    // Observable writes outnumber the small value graph and exhaust the
    // bounded statement analysis without relying on a particular loop lattice.
    for (unsigned i = 0; i < 4500; ++i) x.write(zero, half, 1);
    const std::array facts{ir::ImmutableBufferFacts{0u, fp, 2, {0x00800000u, 0x01000000u}}};
    const auto prepared =
        require(ir::prepare_function(std::make_shared<ir::Function>(x.f), {.immutable_buffers = facts}));
    const auto &stats = prepared.diagnostics.optimizations;
    auto fallback_count = [&](std::string_view reason) {
        std::size_t count = 0;
        for (const auto &fallback : stats.fallbacks)
            if (fallback.reason == reason) count += fallback.count;
        return count;
    };
    check(fallback_count("floating-exposure-work-budget") == 1 && fallback_count("floating-exposure-prior-budget") >= 1,
          "later preparation rounds repeated exhausted floating analysis");
    check(stats.immutable_reads_reused > 0 && stats.expressions_reused > 0,
          "floating exposure budget fallback disabled runtime snapshot reuse");
    check(count_kind(*prepared.function, ir::NodeKind::buffer_read) == 2,
          "protected duplicate immutable reads were not eliminated");
    check(prepared.function->private_allocations.empty() &&
              count_kind(*prepared.function, ir::NodeKind::private_read) == 0,
          "budget fixture did not introduce scalar locals for merged private storage");
    const auto first_flow =
        std::find_if(prepared.diagnostics.optimization_passes.begin(), prepared.diagnostics.optimization_passes.end(),
                     [](const auto &pass) { return pass.name == "structured-dataflow"; });
    check(first_flow != prepared.diagnostics.optimization_passes.end() && first_flow->before.private_allocations == 1 &&
              first_flow->after.locals > first_flow->before.locals,
          "budget fixture did not exercise newly scalarized locals in a later preparation round");
    const auto first_cleanup =
        std::find_if(first_flow, prepared.diagnostics.optimization_passes.end(),
                     [](const auto &pass) { return pass.name == "constant-cfg-dce"; });
    check(first_cleanup != prepared.diagnostics.optimization_passes.end() &&
              first_cleanup->before.private_allocations == 1 && first_cleanup->after.private_allocations == 0,
          "cleanup did not compact scalarized private storage with its dead reads");
    check(std::none_of(prepared.function->nodes.begin(), prepared.function->nodes.end(),
                       [](const auto &node) {
                           return node.kind == ir::NodeKind::constant && node.type.scalar == runes::ScalarKind::f32 &&
                                  ((node.immediate[0] & 0x7fffffffu) == 0x00800000u ||
                                   (node.immediate[0] & 0x7fffffffu) == 0x01000000u);
                       }),
          "bounded analysis fallback allowed upstream floating literal exposure");
}

void branch_environment_scaling() {
    Fixture x;
    x.f.parameters.push_back(
        {"in", runes::ParameterKind::buffer, runes::type_of<std::uint32_t>(), runes::ResourceAccess::read});
    x.f.parameters.push_back(
        {"out", runes::ParameterKind::buffer, runes::type_of<std::uint32_t>(), runes::ResourceAccess::write});
    const auto zero = x.constant(0), one = x.constant(1), two = x.constant(2);
    const auto input = x.local(x.node({.kind = ir::NodeKind::buffer_read,
                                       .type = runes::type_of<std::uint32_t>(),
                                       .operands = {zero, ir::invalid_node, ir::invalid_node, ir::invalid_node},
                                       .index = 0}));
    std::vector<ir::NodeId> snapshots;
    for (unsigned i = 0; i < 1024; ++i)
        snapshots.push_back(x.local(x.binary(runes::BinaryOp::add, input, x.constant(i))));
    const auto counter = x.local(zero);
    const auto condition = x.binary(runes::BinaryOp::equal, input, x.constant(3), runes::type_of<bool>());
    for (unsigned i = 0; i < 96; ++i) {
        const auto yes = static_cast<ir::BlockId>(x.f.blocks.size()), no = yes + 1;
        x.f.blocks.push_back({.id = yes});
        x.f.blocks.push_back({.id = no});
        x.statement(
            {.kind = ir::StatementKind::assign_local,
             .operands = {counter, x.binary(runes::BinaryOp::add, counter, one), ir::invalid_node, ir::invalid_node}},
            yes);
        x.statement(
            {.kind = ir::StatementKind::assign_local,
             .operands = {counter, x.binary(runes::BinaryOp::add, counter, two), ir::invalid_node, ir::invalid_node}},
            no);
        x.statement({.kind = ir::StatementKind::if_,
                     .operands = {condition, ir::invalid_node, ir::invalid_node, ir::invalid_node},
                     .body = yes,
                     .else_body = no});
    }
    for (unsigned i = 0; i < snapshots.size(); ++i) x.write(x.constant(i), snapshots[i], 1);
    x.write(x.constant(static_cast<std::uint32_t>(snapshots.size())), counter, 1);
    auto recorded = std::make_shared<ast::Function>(runes::tests::ast_fixture(x.f));
    const auto expanded = require(ir::lower_entry(recorded, {.specialize_calls = true}));
    const auto prepared = require(ir::prepare_function(expanded.function));
    if (std::getenv("RUNES_IR_PROFILE"))
        std::cout << "branch_environment expansion_ms=" << expanded.diagnostics.expansion_ms
                  << " optimization_ms=" << prepared.diagnostics.optimization_ms << '\n';
    const auto device = interpreter::create_device();
    for (const auto input_word : {3u, 7u}) {
        const std::array words{input_word};
        auto input_buffer = require(device.create_buffer<std::uint32_t>(words));
        auto output = device.create_buffer<std::uint32_t>(snapshots.size() + 1);
        auto pipeline = require(device.implementation()->compile(prepared.function, {.optimize_ir = false}));
        rhi::CommandList commands;
        commands.commands.push_back(
            rhi::DispatchCommand{pipeline, {input_buffer.binding(), output.binding()}, {1, 1, 1}, {1, 1, 1}});
        auto stream = require(device.implementation()->default_stream());
        require(require(rhi::submit_commands(device.implementation(), stream, std::move(commands)))->wait());
        const auto actual = require(output.download());
        for (unsigned i = 0; i < snapshots.size(); ++i)
            check(actual[i] == input_word + i, "branch environment changed an earlier immutable snapshot");
        check(actual.back() == (input_word == 3u ? 96u : 192u), "branch environment lost a conditional mutable store");
    }
}

} // namespace
int main(int argc, char **argv) {
    try {
        folding_and_modes();
        prune_before_flow_analysis();
        long_snapshot_chain();
        invalid_and_error_preservation();
        exact_integer_conversions();
        ordered_operations();
        recorded_stages();
        unreferenced_block_operands_stay_unscanned();
        immutable_value_classes();
        dataflow_snapshot_and_private_state();
        immutable_integer_domains();
        bounded_private_partial_evaluation();
        zero_trip_complex_bodies();
        unrolled_float_protection();
        protected_induction_unroll();
        unmodeled_float_conversion();
        loop_backedge_fixed_points();
        demanded_vector_components();
        subnormal_fact_contracts();
        protected_budget_runtime_reuse();
        branch_environment_scaling();
        if (argc == 2 && std::string_view{argv[1]} == "--vulkan") {
#ifdef RUNES_TEST_VULKAN
            native_parity();
#else
            return 77;
#endif
        } else
            check(argc == 1, "expected no argument or --vulkan");
        std::cout << "IR preparation contracts passed\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
