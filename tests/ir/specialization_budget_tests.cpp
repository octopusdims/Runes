#include "../common/recording.hpp"
#include "ir/passes/dataflow.hpp"
#include "../common/backend_device.hpp"
#include <runes/dsl.hpp>
#include <runes/math.hpp>
#include <array>
#include <bit>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
using namespace runes;
namespace {
void check(bool x, const char *m) {
    if (!x) throw std::runtime_error(m);
}
template <class T> T require(std::expected<T, Error> x) {
    if (!x) throw std::runtime_error(x.error().describe());
    return std::move(*x);
}
void require(std::expected<void, Error> x) {
    if (!x) throw std::runtime_error(x.error().describe());
}
auto kernel(unsigned regions, bool unsafe = false) {
    return Kernel1D{[=](BufferRead<float> coefficient, BufferRead<float> cosines, BufferWrite<float> out) {
        auto id = dispatch_id().x;
        auto a = coefficient.read(id);
        auto c = cosines.read(id);
        if_(c > 1e-8f, [&] {
            auto path = 1.f / runes::max(c, 1e-6f);
            for (unsigned i = 0; i < regions; ++i) {
                const auto scale = unsafe ? std::numeric_limits<float>::max() : static_cast<float>(i + 1);
                out.write(id * regions + i, runes::exp(a * -(path * scale)));
            }
        });
    }};
}
std::vector<ir::ImmutableBufferFacts> table() {
    return {{0, runes::type_of<float>(), 2, {0x80000000u, std::bit_cast<std::uint32_t>(.125f)}}};
}
ir::OptimizationOptions options(std::span<const ir::ImmutableBufferFacts> facts,
                                std::size_t max_specializations_per_region) {
    return {.immutable_buffers = facts,
            .max_specializations_per_region = max_specializations_per_region,
            .max_growth_percent = 1000};
}
std::vector<float> execute(Device &device, std::shared_ptr<const ir::Function> f, unsigned regions,
                           std::size_t count = 2) {
    const std::array a{-0.f, .125f};
    const std::array c{.5f, 1.f};
    auto coefficient = require(device.create_buffer<float>(a));
    auto cosines = require(device.create_buffer<float>(c));
    auto output = device.create_buffer<float>(count * regions);
    auto p = require(device.implementation()->compile(f, {.optimize_ir = false}));
    detail::CommandList commands;
    commands.commands.push_back(detail::DispatchCommand{p,
                                                        {coefficient.binding(), cosines.binding(), output.binding()},
                                                        {static_cast<unsigned>(count), 1, 1},
                                                        {1, 1, 1}});
    auto stream = require(device.implementation()->default_stream());
    require(require(detail::submit_commands(device.implementation(), stream, std::move(commands)))->wait());
    return require(output.download());
}
void parity(const std::vector<float> &a, const std::vector<float> &b) {
    check(a.size() == b.size(), "output shape");
    for (std::size_t i = 0; i < a.size(); ++i)
        check((std::isnan(a[i]) && std::isnan(b[i])) ||
                  std::bit_cast<std::uint32_t>(a[i]) == std::bit_cast<std::uint32_t>(b[i]),
              "FP result/exception changed");
}
std::size_t fallback(const ir::OptimizationStatistics &s, std::string_view name) {
    for (const auto &r : s.fallbacks)
        if (r.reason == name) return r.count;
    return 0;
}
void all(Device &device) {
    auto k = kernel(8);
    check(!k.build_error(), "recording failed");
    auto facts = table();
    auto ref = execute(device, runes::test::executable_ptr(k), 8);
    for (auto cap : {0u, 1u, 4u}) {
        auto o = options(facts, cap);
        auto p = require(ir::prepare_function(runes::test::executable_ptr(k), o));
        const auto expected = cap ? 8u : 0u;
        std::cout << "cap=" << cap << " regions=" << p.diagnostics.optimizations.value_classes_specialized << '\n';
        check(p.diagnostics.optimizations.value_classes_specialized == expected, "per-region allowance differs");
        parity(ref, execute(device, p.function, 8));
    }
    for (bool nodes : {false, true}) {
        auto o = options(facts, 4);
        if (nodes)
            o.max_added_nodes = 0;
        else
            o.max_added_statements = 0;
        auto p = require(ir::prepare_function(runes::test::executable_ptr(k), o));
        check(p.diagnostics.optimizations.value_classes_specialized == 0, "global zero growth ignored");
        check(p.diagnostics.optimizations.specialization_nodes_added == 0 &&
                  p.diagnostics.optimizations.specialization_statements_added == 0,
              "failed growth consumed allowance");
        parity(ref, execute(device, p.function, 8));
    }
    auto o = options(facts, 4);
    o.max_added_statements = 8;
    auto limited = require(ir::prepare_function(runes::test::executable_ptr(k), o));
    check(limited.diagnostics.optimizations.value_classes_specialized == 2 &&
              limited.diagnostics.optimizations.specialization_statements_added == 8,
          "entry statement budget reset between regions/passes");
    parity(ref, execute(device, limited.function, 8));
    o = options(facts, 4);
    o.max_added_nodes = 5;
    auto limited_nodes = require(ir::prepare_function(runes::test::executable_ptr(k), o));
    check(limited_nodes.diagnostics.optimizations.value_classes_specialized == 1 &&
              limited_nodes.diagnostics.optimizations.specialization_nodes_added == 5,
          "entry node budget reset between regions/passes");
    parity(ref, execute(device, limited_nodes.function, 8));
    o = options(facts, 4);
    o.max_growth_percent = 0;
    auto relative = require(ir::prepare_function(runes::test::executable_ptr(k), o));
    check(relative.diagnostics.optimizations.value_classes_specialized == 0, "entry relative growth ignored");
    auto unsafe = kernel(8, true);
    auto unsafe_prepared = require(ir::prepare_function(runes::test::executable_ptr(unsafe), options(facts, 4)));
    check(unsafe_prepared.diagnostics.optimizations.value_classes_specialized == 0, "potential zero*Inf specialized");
    parity(execute(device, runes::test::executable_ptr(unsafe), 8), execute(device, unsafe_prepared.function, 8));
    // Find the exact charge for one successful proof, then exhaust during its
    // final proof step. No partial guard, constant or growth commit may remain.
    auto one = kernel(1);
    auto original = *runes::test::executable_ptr(one);
    auto success = original;
    auto configured = options(facts, 4);
    ir::OptimizationStatistics successful;
    ir::detail::SpecializationWorkBudget full;
    ir::detail::StructuredDataflow full_flow{success, successful, configured, false, &full};
    full_flow.run();
    check(successful.value_classes_specialized == 1, "single proof did not specialize");
    // A preparation captures its policy when constructed. Later caller changes
    // must neither revoke the proof budget nor leave a dangling configuration.
    auto captured_function = original;
    auto caller_policy = configured;
    ir::OptimizationStatistics captured_stats;
    ir::detail::StructuredDataflow captured_flow{captured_function, captured_stats, caller_policy};
    caller_policy.max_specializations_per_region = 0;
    caller_policy.max_added_nodes = 0;
    captured_flow.run();
    check(captured_stats.value_classes_specialized == 1, "pass borrowed mutable caller policy");
    parity(execute(device, runes::test::executable_ptr(one), 1),
           execute(device, std::make_shared<ir::Function>(captured_function), 1));
    const auto spent = ir::detail::SpecializationWorkBudget::default_limit - full.remaining;
    check(spent > 10, "work accounting did not charge real proof");
    auto stopped = original;
    ir::OptimizationStatistics stopped_stats;
    ir::detail::SpecializationWorkBudget ledger{.remaining = spent - 1};
    ir::detail::StructuredDataflow stopped_flow{stopped, stopped_stats, configured, false, &ledger};
    stopped_flow.run();
    check(ledger.exhausted && ledger.remaining == 0, "mid-region ledger did not exhaust");
    check(stopped_stats.value_classes_specialized == 0 && stopped_stats.specialization_nodes_added == 0 &&
              stopped_stats.specialization_statements_added == 0,
          "partial proof committed growth/guard");
    auto disabled = original;
    auto disabled_options = options(facts, 0);
    ir::OptimizationStatistics disabled_stats;
    ir::detail::StructuredDataflow disabled_flow{disabled, disabled_stats, disabled_options};
    disabled_flow.run();
    check(ir::stable_hash(stopped) == ir::stable_hash(disabled), "exhausted proof left partial IR/facts");
    require(ir::validate(stopped));
    parity(execute(device, runes::test::executable_ptr(one), 1),
           execute(device, std::make_shared<ir::Function>(stopped), 1));
    // Share the exhausted ledger with a later flow: no renewed scan allowance.
    auto next = original;
    ir::OptimizationStatistics next_stats;
    ir::detail::StructuredDataflow next_flow{next, next_stats, configured, false, &ledger};
    next_flow.run();
    check(ledger.remaining == 0 && next_stats.value_classes_specialized == 0 &&
              fallback(next_stats, "specialization-analysis-work-budget") > 0,
          "shared work budget renewed");
    check(ir::stable_hash(next) == ir::stable_hash(disabled), "post-exhaustion fallback changed IR");
    auto deep = original;
    ir::NodeId exp_id = ir::invalid_node;
    for (const auto &n : deep.nodes)
        if (n.kind == ir::NodeKind::intrinsic && n.intrinsic == runes::IntrinsicOp::exp) exp_id = n.id;
    check(exp_id != ir::invalid_node, "deep test exp missing");
    auto source = deep.node(exp_id).operands[0];
    for (unsigned i = 0; i < 300; ++i) {
        const auto id = static_cast<ir::NodeId>(deep.nodes.size());
        deep.nodes.push_back({.id = id,
                              .kind = ir::NodeKind::unary,
                              .type = runes::type_of<float>(),
                              .operands = {source, ir::invalid_node, ir::invalid_node, ir::invalid_node},
                              .unary = runes::UnaryOp::negate});
        source = id;
    }
    deep.node(exp_id).operands[0] = source;
    require(ir::validate(deep));
    ir::OptimizationStatistics deep_stats;
    ir::detail::StructuredDataflow deep_flow{deep, deep_stats, configured};
    deep_flow.run();
    check(fallback(deep_stats, "specialization-analysis-depth-budget") > 0 && deep_stats.value_classes_specialized == 0,
          "deep discovery did not conservatively reject complete region");
    std::cout << "one-region work=" << spent << " partial-proof rollback and cross-flow exhaustion passed\n";
}
std::vector<float> execute_large(Device &device, std::shared_ptr<const ir::Function> f, std::size_t count) {
    std::vector<float> a(count), c(count, .5f);
    for (std::size_t i = 0; i < count; ++i) a[i] = i % 2 ? .125f : -0.f;
    auto coefficient = require(device.create_buffer<float>(a));
    auto cosines = require(device.create_buffer<float>(c));
    auto output = device.create_buffer<float>(count);
    auto p = require(device.implementation()->compile(f, {.optimize_ir = false}));
    detail::CommandList commands;
    commands.commands.push_back(detail::DispatchCommand{p,
                                                        {coefficient.binding(), cosines.binding(), output.binding()},
                                                        {static_cast<unsigned>(count), 1, 1},
                                                        {1, 1, 1}});
    auto stream = require(device.implementation()->default_stream());
    require(require(detail::submit_commands(device.implementation(), stream, std::move(commands)))->wait());
    return require(output.download());
}
void scan_tests(Device &device) {
    for (unsigned index : {0u, 1u, 2u, 0xffffffffu}) {
        auto fixed = Kernel1D{[=](BufferRead<float> coefficient, BufferRead<float>, BufferWrite<float> out) {
            out.write(dispatch_id().x, coefficient.read(index));
        }};
        auto facts = table();
        auto prepared = require(ir::prepare_function(runes::test::executable_ptr(fixed), options(facts, 4)));
        bool anchor = false;
        for (const auto &n : prepared.function->nodes) anchor |= n.kind == ir::NodeKind::buffer_read;
        check(anchor, "fixed-index fact deleted the read/bounds effect");
        if (index < 2) {
            parity(execute(device, runes::test::executable_ptr(fixed), 1), execute(device, prepared.function, 1));
        } else if (device.name().find("interpreter") != std::string::npos) {
            for (auto f : {runes::test::executable_ptr(fixed), prepared.function}) {
                bool rejected = false;
                try {
                    (void)execute(device, f, 1);
                } catch (const std::runtime_error &) {
                    rejected = true;
                }
                check(rejected, "out-of-range immutable index lost its runtime fault");
            }
        }
    }
    for (bool independent : {false, true}) {
        auto correlated =
            Kernel1D{[=](BufferRead<float> coefficient, BufferRead<float> cosines, BufferWrite<float> out) {
                const auto id = dispatch_id().x;
                const auto a = coefficient.read(id);
                const auto c = cosines.read(independent ? id ^ 1u : id);
                if_(c > 1e-8f, [&] { out.write(id, runes::exp(a * -(1.f / runes::max(c, 1e-6f)))); });
            }};
        auto facts = table();
        facts.push_back({1, runes::type_of<float>(), 2, {std::bit_cast<std::uint32_t>(.5f), 0x3f800000u}});
        auto prepared = require(ir::prepare_function(runes::test::executable_ptr(correlated), options(facts, 4)));
        if (independent)
            check(prepared.diagnostics.optimizations.value_classes_specialized == 0,
                  "independent index columns were correlated");
        else
            check(prepared.diagnostics.optimizations.value_classes_specialized == 1,
                  "same-index correlation no longer specializes");
        parity(execute(device, runes::test::executable_ptr(correlated), 1), execute(device, prepared.function, 1));
    }
    for (unsigned count : {512u, 1024u}) {
        auto k = kernel(1);
        std::vector<std::uint32_t> words(count);
        for (unsigned i = 0; i < count; ++i) words[i] = i % 2 ? std::bit_cast<std::uint32_t>(.125f) : 0x80000000u;
        std::vector<ir::ImmutableBufferFacts> facts{{0, runes::type_of<float>(), count, std::move(words)}};
        auto configured = options(facts, 4);
        auto f = *runes::test::executable_ptr(k);
        ir::OptimizationStatistics stats;
        constexpr std::size_t generous = 16 * ir::detail::SpecializationWorkBudget::default_limit;
        ir::detail::SpecializationWorkBudget ledger{.remaining = generous};
        ir::detail::StructuredDataflow flow{f, stats, configured, false, &ledger};
        flow.run();
        require(ir::validate(f));
        check(stats.value_classes_specialized == 1 && !ledger.exhausted, "large table proof unexpectedly rejected");
        const auto work = generous - ledger.remaining;
        check(work < 64 * count, "fixed-row proof still rescans entire table");
        // A larger ledger must not alter the proof when the normal limit is
        // already sufficient. Compare direct single-flow IR as well as results.
        auto bounded = *runes::test::executable_ptr(k);
        ir::OptimizationStatistics bounded_stats;
        ir::detail::SpecializationWorkBudget bounded_ledger;
        ir::detail::StructuredDataflow bounded_flow{bounded, bounded_stats, configured, false, &bounded_ledger};
        bounded_flow.run();
        require(ir::validate(bounded));
        check(!bounded_ledger.exhausted && bounded_stats.value_classes_specialized == 1,
              "default ledger did not complete the direct proof");
        check(ir::dump(bounded) == ir::dump(f), "ledger size changed the completed proof IR");
        auto prepared = require(ir::prepare_function(runes::test::executable_ptr(k), configured));
        check(prepared.diagnostics.optimizations.value_classes_specialized == 1,
              "default bounded ledger did not admit the linear proof");
        std::cout << "rows=" << count << " charged_work=" << work
                  << " default_guards=" << prepared.diagnostics.optimizations.value_classes_specialized
                  << " work_fallbacks="
                  << fallback(prepared.diagnostics.optimizations, "specialization-analysis-work-budget") << '\n';
        auto ref = execute_large(device, runes::test::executable_ptr(k), count);
        parity(ref, execute_large(device, std::make_shared<ir::Function>(f), count));
        parity(ref, execute_large(device, std::make_shared<ir::Function>(bounded), count));
        parity(ref, execute_large(device, prepared.function, count));
    }
}
} // namespace
int main(int argc, char **argv) {
    try {
        auto d = require(tests::create_device(argc > 1 ? argv[1] : ""));
        std::cout << d.name() << '\n';
        all(d);
        scan_tests(d);
        std::cout << "specialization budget contracts passed\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
