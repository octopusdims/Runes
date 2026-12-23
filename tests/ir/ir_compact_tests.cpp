#include <runes/ir/passes/pipeline.hpp>
#include <string>
#include <iostream>
#include <stdexcept>

using namespace runes;
using namespace runes::ir;
namespace {
void check(bool result, const char *message) {
    if (!result) throw std::runtime_error(message);
}
void valid(const Function &f) {
    if (const auto result = validate(f); !result) throw std::runtime_error(result.error().describe());
}
struct Fixture {
    Function f;
    Fixture() { f.blocks.push_back({.id = 0}); }
    NodeId node(Node n) {
        n.id = static_cast<NodeId>(f.nodes.size());
        f.nodes.push_back(std::move(n));
        return f.nodes.back().id;
    }
    NodeId constant(std::uint32_t word, Type type = type_of<std::uint32_t>()) {
        return node({.kind = NodeKind::constant, .type = type, .immediate = {word}});
    }
    void write(NodeId index, NodeId value, BlockId block = 0) {
        f.block(block).statements.push_back(
            {.kind = StatementKind::buffer_write, .operands = {index, value, invalid_node, invalid_node}});
    }
};
Fixture basic() {
    Fixture x;
    x.f.parameters.push_back({"out", ParameterKind::buffer, type_of<std::uint32_t>(), ResourceAccess::write});
    const auto zero = x.constant(0), one = x.constant(1);
    x.write(zero, one);
    return x;
}
struct Expected {
    bool changed{};
    std::size_t folded{}, dead_nodes{}, dead_blocks{}, dead_statements{}, dead_dots{};
    bool all_retained{};
};
void run(const char *name, Function f, Expected expected) try {
    valid(f);
    const auto original = dump(f);
    const auto node_count = f.nodes.size(), block_count = f.blocks.size(), dot_count = f.tile_dots.size();
    const auto prepared = prepare_function(std::make_shared<const Function>(f));
    if (!prepared) throw std::runtime_error(prepared.error().describe());
    f = *prepared->function;
    valid(f);
    check(prepared->diagnostics.optimization_passes.size() >= 2, "missing lowering or CFG diagnostics");
    const auto &lowering = prepared->diagnostics.optimization_passes.front();
    check(lowering.name == "aggregate-lowering" && !lowering.changed &&
              lowering.exit_reason == PassExitReason::unchanged && lowering.elapsed_ms >= 0 &&
              lowering.before.nodes == node_count && lowering.after.nodes == node_count &&
              !lowering.node_delta && !lowering.statement_delta, "flat IR lowering measurements differ");
    const auto &statistics = prepared->diagnostics.optimization_passes[1];
    check(statistics.name == "initial-constant-cfg-dce", "initial CFG pass was skipped");
    check((dump(f) != original) == expected.changed, "prepared change differs");
    check(statistics.constants_folded == expected.folded, "fold count differs");
    check(statistics.dead_nodes_removed == expected.dead_nodes, "node removal count differs");
    check(statistics.node_delta == -static_cast<std::ptrdiff_t>(expected.dead_nodes) &&
              statistics.dead_blocks_removed == expected.dead_blocks, "pass growth or CFG benefit differs");
    check(statistics.before.blocks - statistics.after.blocks == expected.dead_blocks, "block removal count differs");
    check(statistics.dead_statements_removed == expected.dead_statements, "statement removal count differs");
    if (expected.all_retained)
        check(f.nodes.size() == node_count && f.blocks.size() == block_count && f.tile_dots.size() == dot_count,
              "a live node, block or tile dot was removed");
    check(f.tile_dots.size() + expected.dead_dots == dot_count, "tile-dot removal count differs");
    if (dot_count && !f.tile_dots.empty()) {
        check(f.tile_dots.size() == 1 && f.block(0).statements[0].kind == StatementKind::tile_dot &&
                  f.block(0).statements[0].index == 0,
              "live tile-dot index was not remapped");
    }
} catch (const std::exception &error) {
    throw std::runtime_error(std::string{name} + ": " + error.what());
}
Fixture tile(bool unused_prefix) {
    Fixture x;
    x.f.shared_allocations = {{type_of<float>(), 1, "a"}, {type_of<float>(), 1, "b"}};
    x.f.private_allocations = {{type_of<float>(), 1, "output"}};
    const TileDot dot{.shared_a = 0, .shared_b = 1, .private_output = 0, .m = 1, .n = 1, .k = 1, .group_size = 1};
    if (unused_prefix) x.f.tile_dots.push_back(dot);
    x.f.tile_dots.push_back(dot);
    x.f.blocks.push_back({.id = 1});
    const auto zero = x.constant(0), one = x.constant(0x3f800000u, type_of<float>());
    x.f.block(1).statements.push_back(
        {.kind = StatementKind::private_write, .operands = {zero, one, invalid_node, invalid_node}});
    x.f.block(0).statements.push_back({.kind = StatementKind::tile_dot, .body = 1, .index = unused_prefix ? 1u : 0u});
    return x;
}
} // namespace

int main() {
    try {
        run("empty-entry", Fixture{}.f, {.all_retained = true});
        run("all-live-write", basic().f, {.all_retained = true});
        {
            auto x = basic();
            x.f.blocks.push_back({.id = 1});
            run("dead-block-only", x.f, {.changed = true, .dead_blocks = 1});
        }
        {
            auto x = basic();
            (void)x.constant(17);
            run("dead-node-only", x.f, {.changed = true, .dead_nodes = 1});
        }
        {
            auto x = basic();
            x.f.shared_allocations = {{type_of<float>(), 1, "a"}, {type_of<float>(), 1, "b"}};
            x.f.private_allocations = {{type_of<float>(), 1, "output"}};
            x.f.tile_dots.push_back(
                {.shared_a = 0, .shared_b = 1, .private_output = 0, .m = 1, .n = 1, .k = 1, .group_size = 1});
            run("dead-dot-only", x.f, {.changed = true, .dead_dots = 1});
        }
        run("all-live-tile", tile(false).f, {.all_retained = true});
        run("tile-index-remap", tile(true).f, {.changed = true, .dead_dots = 1});
        {
            auto x = basic();
            const auto two = x.constant(2);
            const auto sum = x.node({.kind = NodeKind::binary,
                                     .type = type_of<std::uint32_t>(),
                                     .operands = {1, two, invalid_node, invalid_node},
                                     .binary = BinaryOp::add});
            x.write(0, two);
            x.write(0, sum);
            run("prior-fold-with-all-live", x.f, {.changed = true, .folded = 1, .all_retained = true});
        }
        {
            Fixture x;
            x.f.entry = EntryKind::fragment;
            x.f.dimensions = 0;
            (void)x.node({.kind = NodeKind::stage_input, .type = type_of<float4>()});
            const auto color = x.node({.kind = NodeKind::constant, .type = type_of<float4>()});
            x.f.block(0).statements.push_back(
                {.kind = StatementKind::set_color, .operands = {color, invalid_node, invalid_node, invalid_node}});
            run("unused-raster-stage-input-kept", x.f, {.all_retained = true});
        }
        {
            auto x = basic();
            x.f.parameters.push_back({"in", ParameterKind::buffer, type_of<std::uint32_t>(), ResourceAccess::read});
            const auto read = x.node({.kind = NodeKind::buffer_read,
                                      .type = type_of<std::uint32_t>(),
                                      .operands = {0, invalid_node, invalid_node, invalid_node},
                                      .index = 1});
            x.f.block(0).statements.push_back(
                {.kind = StatementKind::expression, .operands = {read, invalid_node, invalid_node, invalid_node}});
            run("unused-bounds-effect-kept", x.f, {.all_retained = true});
        }
        std::cout << "IR compaction contracts passed\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
