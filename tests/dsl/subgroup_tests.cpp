#include "../common/recording.hpp"
#include "../common/backend_device.hpp"
#ifdef RUNES_TEST_MSL
#include <runes/codegen/msl.hpp>
#endif
#include <runes/compute.hpp>
#include <runes/runtime/compute_features.hpp>
#include <runes/dsl/subgroup.hpp>
#include <runes/ir/collective.hpp>
#ifdef RUNES_TEST_SPIRV
#include <runes/codegen/spirv.hpp>
#endif
#include <algorithm>
#include <array>
#include <iostream>
#include <stdexcept>

using namespace runes;
namespace {
void check(bool value, const char *message) {
    if (!value) throw std::runtime_error(message);
}
template <class T> T take(std::expected<T, Error> value) {
    if (!value) throw std::runtime_error(value.error().describe());
    return std::move(*value);
}
void take(std::expected<void, Error> value) {
    if (!value) throw std::runtime_error(value.error().describe());
}
void rejected(const auto &kernel, const char *message) {
    check(kernel.build_error().has_value(), message);
    check(kernel.build_error()->code == ErrorCode::divergent_barrier, "wrong collective control error");
    check(kernel.build_error()->location.line != 0, "collective error lost source location");
}
void collective_diagnostic_order() {
    Kernel1D kernel = [] {
        (void)subgroup_sum(def(1.f));
        (void)subgroup_sum(def(2.f));
    };
    auto body = std::make_shared<ir::Function>(runes::tests::executable(kernel));
    std::vector<ir::NodeId> sums;
    for (auto &node : body->nodes) {
        if (!ir::is_collective(node.kind)) continue;
        node.location = {.file = "collective-diagnostics",
                         .line = 101u + std::uint32_t(sums.size()),
                         .column = 7,
                         .function = "ordered_validation"};
        sums.push_back(node.id);
    }
    check(sums.size() == 2, "collective diagnostic fixture changed");
    auto recorded = runes::tests::ast_fixture(*body);
    take(ir::validate(*body));
    take(ast::validate(runes::tests::ast_fixture(*body)));
    const auto check_error = [&](const auto &result, const char *message, bool ordinary) {
        check(!result, "invalid collective fixture was accepted");
        const auto &error = result.error();
        check(error.code == ErrorCode::invalid_program && error.message == message,
              "collective diagnostic code/message changed");
        check(error.location.file == "collective-diagnostics" && error.location.line == 101 &&
                  error.location.column == 7 && error.location.function == "ordered_validation",
              "collective diagnostic lost first-node source location");
        check(error.node_id == (ordinary ? sums[0] : ir::invalid_node),
              "collective diagnostic node attribution changed");
    };
    auto &statements = body->blocks[body->entry_block].statements;
    const ir::Statement anchor{.kind = ir::StatementKind::expression,
                               .operands = {sums[0], ir::invalid_node, ir::invalid_node, ir::invalid_node}};
    statements = {anchor, anchor};
    check_error(ir::validate(*body), "value has multiple declarations", true);
    check_error(ast::validate(runes::tests::ast_fixture(*body)), "recorded local has multiple declarations", false);
    statements.clear();
    check_error(ir::validate(*body), "collective result requires one anchored expression statement", true);
    check_error(ast::validate(runes::tests::ast_fixture(*body)),
                "collective result requires one anchored expression statement", false);
    // Existing type errors must still precede orphan-anchor detection.
    body->nodes[sums[0]].type = runes::type_of<std::uint32_t>();
    const auto ordinary_type = ir::validate(*body);
    const auto recorded_type = ast::validate(runes::tests::ast_fixture(*body));
    check(!ordinary_type && !recorded_type && ordinary_type.error().code == ErrorCode::type_mismatch &&
              recorded_type.error().code == ErrorCode::type_mismatch && ordinary_type.error().node_id == sums[0] &&
              recorded_type.error().node_id == sums[0],
          "collective orphan scan took precedence over type validation");
}
void validation() {
    collective_diagnostic_order();
    rejected(Kernel1D{[] { if_(thread_id().x == 0u, [] { (void)subgroup_sum(def(1.f)); }); }},
             "divergent branch collective accepted");
    rejected(Kernel1D{[] { for_(thread_id().x, [](UInt) { (void)subgroup_sum(def(1.f)); }); }},
             "divergent loop collective accepted");
    rejected(Kernel1D{[] {
                 for_(3u, [](UInt) {
                     if_(thread_id().x == 0u, [] { continue_(); });
                     (void)subgroup_sum(def(1.f));
                 });
             }},
             "divergent continue collective accepted");
    rejected(Kernel1D{[] {
                 for_(3u, [](UInt) {
                     (void)subgroup_sum(def(1.f));
                     if_(thread_id().x == 0u, [] { break_(); });
                 });
             }},
             "divergent break collective accepted");
    rejected(Kernel1D{[] {
                 if_(thread_id().x == 0u, [] { return_(); });
                 (void)subgroup_sum(def(1.f));
             }},
             "early return collective accepted");
    rejected(Kernel1D{[] {
                 Var<std::uint32_t> count = 2u;
                 while_([&] { return count.load() > 0u; },
                        [&] {
                            (void)subgroup_sum(def(1.f));
                            count.store(thread_id().x);
                        });
             }},
             "loop fixed point lost collective divergence");
    Callable<float(float)> reduce = [](Float x) { return subgroup_sum(x); };
    check(!reduce.build_error(), "standalone collective Callable failed recording");
    rejected(Kernel1D{[reduce] { if_(thread_id().x == 0u, [&] { (void)reduce(def(1.f)); }); }},
             "Callable expansion lost collective control dependence");
    Kernel1D accepted = [reduce](BufferWrite<float> out) {
        Var<float> x = 0.f;
        if_(thread_id().x % 2u == 0u, [&] { x.store(2.f); });
        if_(threadgroup_id().x == 0u, [&] {
            for_(3u, [&](UInt i) {
                if_(i == 1u, [] { continue_(); });
                const auto sum = reduce(x.load());
                out.write(dispatch_id().x, sum + sum);
                if_(i == 2u, [] { break_(); });
            });
        });
    };
    if (accepted.build_error()) throw std::runtime_error(accepted.build_error()->describe());
    auto prepared = take(ir::prepare_function(runes::tests::executable_ptr(accepted)));
    check(ir::has_collectives(*prepared.function), "optimization removed collective effect");
#ifdef RUNES_TEST_MSL
    auto msl = take(codegen::generate_msl(*prepared.function));
    check(msl.find("simd_sum(") != std::string::npos, "MSL collective lowering missing");
#endif
    Kernel1D unused = [] { (void)subgroup_sum(def(1.f)); };
    auto optimized = take(ir::prepare_function(runes::tests::executable_ptr(unused)));
    check(ir::has_collectives(*optimized.function), "unused collective was treated as pure math");
    auto raw = *optimized.function;
    raw.entry = runes::EntryKind::vertex;
    check(!ir::validate(raw), "collective accepted in a raster stage");
    raw.entry = runes::EntryKind::compute;
    raw.blocks[raw.entry_block].statements.clear();
    const auto sum = std::find_if(raw.nodes.begin(), raw.nodes.end(), [](const auto &node) {
                         return ir::is_collective(node.kind);
                     })->id;
    raw.blocks[raw.entry_block].statements.push_back(
        {.kind = ir::StatementKind::expression,
         .operands = {sum, ir::invalid_node, ir::invalid_node, ir::invalid_node}});
    raw.blocks[raw.entry_block].statements.push_back(raw.blocks[raw.entry_block].statements.back());
    check(!ir::validate(raw), "duplicate collective anchor accepted");
    raw.blocks[raw.entry_block].statements.pop_back();
    raw.blocks[raw.entry_block].statements.clear();
    check(!ir::validate(raw), "unanchored collective node accepted");
    raw.blocks[raw.entry_block].statements.push_back(
        {.kind = ir::StatementKind::expression,
         .operands = {sum, ir::invalid_node, ir::invalid_node, ir::invalid_node}});
    raw.nodes[sum].type = runes::type_of<std::uint32_t>();
    check(!ir::validate(raw), "malformed collective type accepted");
#ifdef RUNES_TEST_SPIRV
    auto spirv = take(codegen::compile_spirv(*prepared.function));
    check(spirv.assembly.find("OpGroupNonUniformFAdd") != std::string::npos &&
              spirv.assembly.find("OpCapability GroupNonUniformArithmetic") != std::string::npos,
          "SPIR-V collective lowering missing");
#endif
#ifdef RUNES_TEST_MSL
    Kernel1D ordinary = [](BufferWrite<float> out) { out.write(dispatch_id().x, 1.f); };
    check(take(codegen::generate_msl(runes::tests::executable(ordinary))).find("threads_per_simdgroup") ==
              std::string::npos,
          "ordinary kernel acquired subgroup ABI parameters");
#endif
}

bool available(const ComputeFeature &f) { return f.known && f.supported && f.enabled && f.lowered; }
void native(Device &device) {
    constexpr std::uint32_t block = 128, count = block * 3;
    Kernel1D kernel = [](BufferWrite<std::uint32_t> metadata, BufferWrite<float> out) {
        set_block_size(block);
        const auto id = dispatch_id().x, group = threadgroup_id().x;
        const auto count = subgroup_sum(def(1.f));
        Var<float> masked = 0.f;
        if_(subgroup_lane_id() % 2u == 0u, [&] { masked.store(2.f); });
        const auto value = subgroup_sum(cast<float>(group + 1u));
        const auto active_mask = subgroup_sum(masked.load());
        Var<float> repeated = 0.f;
        for_(3u, [&](UInt i) {
            if_(i == 1u, [] { continue_(); });
            repeated.store(repeated.load() + subgroup_sum(def(1.f)));
        });
        metadata.write(id * 2u, subgroup_lane_id());
        metadata.write(id * 2u + 1u, subgroup_size());
        out.write(id * 5u, count);
        out.write(id * 5u + 1u, value);
        out.write(id * 5u + 2u, value + value); // one anchored reduction, reused snapshot
        out.write(id * 5u + 3u, repeated.load());
        out.write(id * 5u + 4u, active_mask);
    };
    auto features = query_compute_features(device);
    const bool supported = features && available(features->subgroup.size_query) &&
                           available(features->subgroup.lane_id_query) && available(features->subgroup.sum_f32);
    if (!supported) {
        const auto pipeline = device.compile(kernel);
        check(!pipeline && pipeline.error().code == ErrorCode::unsupported,
              "unsupported backend silently accepted native subgroups");
        Kernel1D size_query = [](BufferWrite<std::uint32_t> out) { out.write(0u, subgroup_size()); };
        Kernel1D lane_query = [](BufferWrite<std::uint32_t> out) { out.write(0u, subgroup_lane_id()); };
        if (!features || !available(features->subgroup.size_query)) {
            const auto result = device.compile(size_query);
            check(!result && result.error().code == ErrorCode::unsupported, "unsupported size query accepted");
        }
        if (!features || !available(features->subgroup.lane_id_query)) {
            const auto result = device.compile(lane_query);
            check(!result && result.error().code == ErrorCode::unsupported, "unsupported lane query accepted");
        }
        return;
    }
    constexpr auto group = block;
    for (const auto optimize : {false, true}) {
        auto pipeline = take(device.compile(kernel, {.optimize_ir = optimize}));
        auto metadata = device.create_buffer<std::uint32_t>(count * 2);
        auto output = device.create_buffer<float>(count * 5);
        CommandEncoder commands;
        take(commands.dispatch(pipeline(metadata, output), count));
        take(take(device.submit(std::move(commands))).wait());
        const auto ids = take(metadata.download());
        const auto actual = take(output.download());
        for (std::uint32_t i = 0; i < count; ++i) {
            const auto width = ids[i * 2 + 1];
            check(width > 0 && ids[i * 2] < width, "invalid native subgroup builtins");
            check(group % width == 0, "test fixture needs a whole number of native subgroup widths");
            check(actual[i * 5] == float(width), "subgroup sum missed participating lanes");
            check(actual[i * 5 + 1] == float(width * (i / group + 1)), "subgroup sum crossed workgroups");
            check(actual[i * 5 + 2] == 2 * actual[i * 5 + 1], "subgroup result snapshot re-executed incorrectly");
            check(actual[i * 5 + 3] == 2 * float(width), "uniform-loop collective state incorrect");
            check(actual[i * 5 + 4] == 2 * float((width + 1) / 2), "masked neutral reduction did not reconverge");
        }
        CommandEncoder rejected;
        const auto partial = rejected.dispatch(pipeline(metadata, output), count - 1);
        check(!partial && partial.error().code == ErrorCode::invalid_binding && rejected.empty(),
              "collective partial threadgroup was recorded");
    }
    // Query-only kernels have no convergence effect and keep partial dispatch.
    Kernel1D query = [](BufferWrite<std::uint32_t> out) {
        set_block_size(block);
        out.write(dispatch_id().x, subgroup_size());
    };
    auto pipeline = take(device.compile(query));
    auto output = device.create_buffer<std::uint32_t>(group - 1);
    CommandEncoder commands;
    take(commands.dispatch(pipeline(output), group - 1));
    take(take(device.submit(std::move(commands))).wait());
    for (auto size : take(output.download())) check(size > 0, "partial query returned zero subgroup size");
}
} // namespace
int main(int argc, char **argv) {
    try {
        validation();
        auto device = tests::create_device(argc > 1 ? argv[1] : "");
        if (!device) {
            std::cerr << device.error().describe() << '\n';
            return device.error().code == ErrorCode::backend_unavailable ? 77 : 1;
        }
        native(*device);
        std::cout << "subgroup validation, snapshot and native/unsupported gates passed\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
