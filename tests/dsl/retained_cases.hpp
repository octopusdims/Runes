#pragma once

#include <runes/dsl/subgroup.hpp>
#include <runes/ir/translators/ast2ir.hpp>
#include <string_view>

struct RetainedInput {
    ReadBuffer<unsigned> data;
    unsigned bias;
};
RUNES_BINDING_GROUP(RetainedInput, data, bias);

namespace {

static_assert(CompileOptions{}.call_policy == CallPolicy::Auto);
constexpr unsigned retained_count = 67u; // Cross a workgroup and a CPU SIMD vector with a partial tail.

void retained_codegen(const ir::Function &function) {
    const auto &module = function.module;
    check(!module.functions.empty(), "no device function reached offline code generation");
    const auto count = [](std::string_view text, std::string_view needle) {
        std::size_t hits{};
        for (auto i = text.find(needle); i != text.npos; i = text.find(needle, i + needle.size())) ++hits;
        return hits;
    };
    (void)count;
#ifdef RUNES_TEST_MSL
    for (const bool indirect : {false, true}) {
        auto artifact = require(codegen::compile_msl(function, {.force_argument_buffer = indirect}));
        check(artifact.bindings.uses_argument_buffer == indirect, "MSL chose the wrong resource path");
        check(count(artifact.source, "__attribute__((noinline)) void runes_callable_") == module.functions.size() &&
                  count(artifact.source, "runes_callable_") == module.functions.size() + module.calls.size(),
              "MSL failed to share retained definitions or lost calls");
    }
#endif
#ifdef RUNES_TEST_SPIRV
    auto artifact = require(codegen::compile_spirv(function));
    check(count(artifact.assembly, " DontInline ") == module.functions.size() &&
              count(artifact.assembly, "OpFunctionCall ") == module.calls.size(),
          "SPIR-V failed to share retained definitions or lost calls");
#endif
}

void retained_groups(Device &device) {
    using Group = BindingGroup<RetainedInput>;
    using Pair = Struct<unsigned, unsigned>;
    auto extra = require(device.create_buffer<unsigned>(std::array{5u}));
    Callable<Pair(Group, unsigned)> load = [extra](Group group, UInt i) {
        return make_struct(group.data.read(i) + group.bias, group.data.size() + extra->read(0u));
    };
    Callable<unsigned(Pair)> total = [](Pair value) { return value.get<0>() + value.get<1>(); };
    Callable<unsigned(Group, unsigned)> nested = [load, total](Group group, UInt i) {
        return total(load(group, i));
    };
    Kernel1D kernel = [nested](Group a, Group b, BufferWrite<unsigned> output) {
        const auto i = dispatch_id().x;
        const auto first = nested(a, i);
        const auto second = nested(b, i);
        output.write(i, first + 3u * second + nested(a, i));
    };
    auto lowered = require(ir::lower_entry(kernel.ast_ptr(), {.call_policy = CallPolicy::Preserve}));
    // Two specializations of each resource-bearing function share one scalar helper.
    check(lowered.function->module.functions.size() == 5 && lowered.function->module.calls.size() == 7,
          "retained specialization did not respect logical slots");
    retained_codegen(*lowered.function);
    auto shader = require(device.compile(kernel, {.call_policy = CallPolicy::Preserve}));
    std::array<unsigned, retained_count> left{}, right{};
    for (unsigned i = 0; i < retained_count; ++i) {
        left[i] = i;
        right[i] = 3u * i;
    }
    auto a = require(device.create_buffer<unsigned>(std::span{left}));
    auto b = require(device.create_buffer<unsigned>(std::span{right}));
    auto output = device.create_buffer<unsigned>(retained_count);
    CommandEncoder commands;
    require(commands.dispatch(shader(RetainedInput{a, 7u}, RetainedInput{b, 13u}, output), retained_count));
    require(require(device.submit(std::move(commands))).wait());
    const auto values = require(output.download());
    for (unsigned i = 0; i < retained_count; ++i)
        check(values[i] == 2u * (left[i] + 7u) + 3u * (right[i] + 13u) + 5u * (retained_count + 5u),
              "nested retained Struct, captured resource or BindingGroup argument changed");
}

void retained_aliases(Device &device) {
    Callable<unsigned(unsigned &, unsigned &, unsigned)> edit = [](Var<unsigned> &a, Var<unsigned> &b, UInt old) {
        a += old;
        b += 3u;
        if_((old & 1u) != 0u, [&] { return_(a + b); });
        b += 5u;
        return a + b + 100u;
    };
    Kernel1D kernel = [edit](BufferWrite<unsigned> output) {
        const auto i = dispatch_id().x;
        Var x = i + 1u;
        Var y = 10u;
        const auto first = edit(x, x, x);
        const auto second = edit(x, y, x);
        const auto third = edit(x, x, x);
        output.write(i, first + 3u * second + 5u * third + x + 7u * y);
    };
    const auto lowered = require(ir::lower_entry(kernel.ast_ptr(), {.call_policy = CallPolicy::Preserve}));
    const auto &module = lowered.function->module;
    check(module.functions.size() == 2 && module.calls.size() == 3 &&
              module.functions[module.calls[0].function].reference_count == 1 &&
              module.functions[module.calls[1].function].reference_count == 2 &&
              module.calls[0].function == module.calls[2].function,
          "repeated and distinct references lost their alias partitions");
    retained_codegen(*lowered.function);
    for (const auto policy : {CallPolicy::Inline, CallPolicy::Auto, CallPolicy::Preserve}) {
        auto shader = require(device.compile(kernel, {.eliminate_dead_private_writes = true,
                                                      .reuse_region_expressions = true, .call_policy = policy}));
        auto output = device.create_buffer<unsigned>(retained_count);
        CommandEncoder commands;
        require(commands.dispatch(shader(output), retained_count));
        require(require(device.submit(std::move(commands))).wait());
        const auto values = require(output.download());
        const auto host = [](unsigned &a, unsigned &b, unsigned old) {
            a += old;
            b += 3u;
            if (old & 1u) return a + b;
            b += 5u;
            return a + b + 100u;
        };
        for (unsigned i = 0; i < retained_count; ++i) {
            unsigned x = i + 1u, y = 10u;
            const auto first = host(x, x, x);
            const auto second = host(x, y, x);
            const auto third = host(x, x, x);
            check(values[i] == first + 3u * second + 5u * third + x + 7u * y,
                  "reference mutation, input snapshot, early return or tail lane changed");
        }
    }
}

void retained_fields(Device &device) {
    using Fields = Struct<unsigned, unsigned, unsigned>;
    Callable<Fields(Fields)> update = [](Fields v) {
        return make_struct(v.get<0>() + 1u, v.get<1>(), v.get<2>() + v.get<1>());
    };
    // The middle field is also used to compute the third. It must stay in the ABI.
    Callable<Fields(Fields)> advance = [](Fields v) {
        return make_struct(v.get<0>() + 1u, v.get<1>(), v.get<2>());
    };
    Kernel1D kernel = [update, advance](BufferWrite<unsigned> out) {
        const auto id = dispatch_id().x;
        auto v = make_struct(id, id + 2u, id + 3u);
        auto result = update(advance(advance(v)));
        out.write(id, result.get<0>() + result.get<1>() + result.get<2>());
    };
    CompilationDiagnostics diagnostics;
    auto shader = require(device.compile(kernel, {.call_policy = CallPolicy::Preserve, .diagnostics = &diagnostics}));
    const auto &module = shader.prepared_ir()->module;
    check(module.functions.size() == 2 && module.functions[0].value_count == 1 &&
              module.functions[1].value_count == 3 && module.calls[0].arguments.size() == 2 &&
              module.calls[1].arguments.size() == 2, "retained field forwarding changed a live input or missed a site");
    check(diagnostics.preparation.optimizations.forwarded_call_fields == 2 &&
              dump_diagnostics(diagnostics.preparation).find("forwarded_call_fields=2") != std::string::npos,
          "retained field savings missing from pass diagnostics");
    retained_codegen(*shader.prepared_ir());
    auto output = device.create_buffer<unsigned>(retained_count);
    CommandEncoder commands;
    require(commands.dispatch(shader(output), retained_count));
    require(require(device.submit(std::move(commands))).wait());
    const auto values = require(output.download());
    for (unsigned i = 0; i < retained_count; ++i)
        check(values[i] == 4u * i + 10u, "retained field forwarding changed execution");
}

void arithmetic_policy(Device &device) {
    Callable<float(float)> helper = [](Float x) {
        Var y = x;
        for (unsigned i = 0; i < 16; ++i) y = (y * .5f + .5f) * 2.f;
        return y.load();
    };
    Kernel1D kernel = [helper](BufferWrite<float> out) {
        const auto id = dispatch_id().x;
        Var y = dsl::cast<float>(id);
        for (unsigned i = 0; i < 8; ++i) y = helper(y);
        out.write(id, y);
    };
    const auto candidate = require(ir::lower_entry(kernel.ast_ptr(), {.call_policy = CallPolicy::Auto,
        .auto_profile = ir::AutoCallProfile::scalar_arithmetic}));
    check(candidate.function->module.functions.size() == 1 && candidate.function->module.calls.size() == 8,
          "repeated arithmetic did not use the selected Auto profile");
    const auto baseline = require(ir::lower_entry(kernel.ast_ptr(), {.call_policy = CallPolicy::Auto,
        .auto_profile = ir::AutoCallProfile::inline_only}));
    check(baseline.function->module.functions.empty(), "inline profile retained arithmetic");
    check(std::none_of(baseline.function->nodes.begin(), baseline.function->nodes.end(), [](const auto &n) {
        return n.type == type_of<bool>();
    }), "straight-line helpers kept a redundant return flag");
    auto baseline_shader = require(device.compile(kernel));
    check(baseline_shader.prepared_ir()->module.functions.empty(), "unqualified Auto profile enabled by default");
    auto shader = require(device.compile(kernel, {.experimental_auto_preserve = true}));
    check(shader.prepared_ir()->module.functions.size() == 1, "Auto trial reused the inline preparation");
    auto fast = require(device.compile(kernel, {.fast_math = true, .experimental_auto_preserve = true}));
    check(fast.prepared_ir()->module.functions.empty(), "Auto trial qualified unmeasured fast math");
    auto output = device.create_buffer<float>(retained_count);
    CommandEncoder commands;
    require(commands.dispatch(shader(output), retained_count));
    require(require(device.submit(std::move(commands))).wait());
    const auto values = require(output.download());
    for (unsigned i = 0; i < retained_count; ++i)
        check(values[i] == float(i + 8 * 16), "Auto changed arithmetic results");
}

void retained_policies(Device &device) {
    Callable<unsigned(BufferReadWrite<unsigned>, unsigned)> next = [](BufferReadWrite<unsigned> buffer, UInt i) {
        return buffer.atomic_fetch_add(i, 1u);
    };
    Kernel1D kernel = [next](BufferReadWrite<unsigned> buffer, BufferWrite<unsigned> output) {
        const auto i = dispatch_id().x;
        Var sum = 0u;
        for (unsigned n = 1; n <= 4; ++n) sum += n * next(buffer, i);
        output.write(i, sum);
    };
    for (const auto policy : {CallPolicy::Inline, CallPolicy::Auto, CallPolicy::Preserve}) {
        const auto lowered = require(ir::lower_entry(kernel.ast_ptr(), {.call_policy = policy}));
        const auto &module = lowered.function->module;
        check(policy == CallPolicy::Inline ? module.functions.empty() && module.calls.empty()
                                          : module.functions.size() == 1 && module.calls.size() == 4,
              "policy did not select the expected repeated body");
        if (policy == CallPolicy::Preserve) retained_codegen(*lowered.function);
        if (policy == CallPolicy::Auto) {
            check(ir::dump_diagnostics(lowered.diagnostics).find("shared body") != std::string::npos,
                  "call decision was omitted from diagnostics");
            const auto baseline = require(ir::lower_entry(kernel.ast_ptr(), {.call_policy = policy, .auto_preserve = false}));
            check(baseline.function->module.functions.empty(), "backend inline baseline was ignored");
        }
        auto shader = require(device.compile(kernel, {.call_policy = policy}));
        const auto expected = policy == CallPolicy::Preserve ? module.functions.size() : 0u;
        check(shader.prepared_ir()->module.functions.size() == expected,
              "runtime preparation ignored the backend baseline or reused a different call policy");
        auto counters = require(device.create_buffer<unsigned>(std::array<unsigned, retained_count>{}));
        auto output = device.create_buffer<unsigned>(retained_count);
        CommandEncoder commands;
        require(commands.dispatch(shader(counters, output), retained_count));
        require(require(device.submit(std::move(commands))).wait());
        check(require(output.download()) == std::vector<unsigned>(retained_count, 20u) &&
                  require(counters.download()) == std::vector<unsigned>(retained_count, 4u),
              "retained atomic invocation was omitted, reordered or replayed");
    }
    Kernel1D mixed = [next](BufferReadWrite<unsigned> buffer) {
        (void)next.with_policy(CallPolicy::Inline)(buffer, 0u);
        (void)next.with_policy(CallPolicy::Preserve)(buffer, 1u);
    };
    for (const auto policy : {CallPolicy::Inline, CallPolicy::Preserve}) {
        const auto lowered = require(ir::lower_entry(mixed.ast_ptr(), {.call_policy = policy}));
        check(lowered.function->module.calls.size() == 1 &&
                  lowered.function->node(lowered.function->module.calls.front().arguments.front()).immediate[0] == 1u,
              "site policy did not override entry policy");
    }
}

// A value argument may read caller-private storage. A conditional inout
// write invalidates facts about that local on the loop backedge as well.
void retained_loop(Device &device) {
    Callable<void(unsigned &, unsigned)> advance = [](Var<unsigned> &x, UInt delta) { x += delta; };
    Kernel1D kernel = [advance](BufferWrite<unsigned> out) {
        const UInt id = dispatch_id().x;
        PrivateArray<unsigned> increments(2u);
        increments.write(0u, 3u);
        increments.write(1u, 7u);
        Var x = id + 1u;
        Var sum = 0u;
        for_(5u, [&](UInt i) {
            const UInt before = x + 1u;
            if_(((id + i) & 1u) == 0u, [&] { advance(x, increments.read(i & 1u)); });
            sum += before + x + 1u;
        });
        out.write(id, sum);
    };
    auto shader = require(device.compile(kernel, {.eliminate_dead_private_writes = true,
                                                  .reuse_region_expressions = true,
                                                  .call_policy = CallPolicy::Preserve}));
    auto output = device.create_buffer<unsigned>(retained_count);
    CommandEncoder commands;
    require(commands.dispatch(shader(output), retained_count));
    require(require(device.submit(std::move(commands))).wait());
    auto actual = require(output.download());
    for (unsigned id = 0; id < retained_count; ++id) {
        unsigned sum = 0, x = id + 1;
        for (unsigned i = 0; i < 5; ++i) {
            const auto before = x + 1;
            if (((id + i) & 1) == 0) x += (i & 1) ? 7 : 3;
            sum += before + x + 1;
        }
        check(actual[id] == sum, "call invalidation lost the private input or loop writeback");
    }
}

void retained_restrictions() {
    const auto restricted = [](auto helper) {
        Kernel1D kernel = [helper](BufferWrite<unsigned> output) { output.write(0u, helper()); };
        check(!kernel.build_error(), "restricted Callable failed ordinary recording");
        const auto rejected = ir::lower_entry(kernel.ast_ptr(), {.call_policy = CallPolicy::Preserve});
        check(!rejected && rejected.error().code == ErrorCode::unsupported &&
                  rejected.error().message.find("cannot preserve Callable") != std::string::npos,
              "explicit Preserve silently accepted an unsupported function");
        const auto fallback = require(ir::lower_entry(kernel.ast_ptr(), {.call_policy = CallPolicy::Auto}));
        check(fallback.function->module.functions.empty(), "Auto retained an unsupported function");
    };
    restricted(Callable<unsigned()>{[] { return dispatch_id().x; }});
    restricted(Callable<unsigned()>{[] { return subgroup_size(); }});
    restricted(Callable<unsigned()>{[] {
        PrivateArray<unsigned> storage(2u);
        storage.write(1u, 7u);
        return storage.read(1u);
    }});
}

void retained_ir_validation() {
    using K = ir::NodeKind;
    using S = ir::StatementKind;
    constexpr auto none = ir::invalid_node;
    const auto u = type_of<unsigned>();
    // A direct IR producer can bypass the DSL restrictions. The outer helper
    // forwards a value and its result slot to the reader, without reading itself.
    ir::Function valid;
    valid.parameters = {{"input", ParameterKind::buffer, u, ResourceAccess::read},
                        {"output", ParameterKind::buffer, u, ResourceAccess::write}};
    valid.nodes = {{0, K::constant, u}, {1, K::local, u}, {2, K::local, u}, {3, K::local, u},
                   {4, K::local, u}, {5, K::local, u}, {6, K::buffer_read, u, {4, none, none, none}}};
    valid.blocks = {{0, {{S::declare_local, {1, none, none, none}},
                         {.kind = S::call, .index = 1},
                         {.kind = S::buffer_write, .operands = {0, 1, none, none}, .index = 1}}},
                    {1, {{.kind = S::call, .index = 0}}},
                    {2, {{S::assign_local, {5, 6, none, none}}}}};
    valid.module.functions = {{2, {4, 5}, 1, 0, {0}}, {1, {2, 3}, 1, 0, {0}}};
    valid.module.calls = {{0, {2, 3}}, {1, {0, 1}}};
    require(ir::validate(valid));
    auto different = valid;
    different.module.calls[0].arguments[0] = 0;
    require(ir::validate(different));
    check(ir::stable_hash(valid) != ir::stable_hash(different), "cache key omitted call arguments");
    different = valid;
    different.module.functions[0].reference_count = 1;
    require(ir::validate(different));
    check(ir::stable_hash(valid) != ir::stable_hash(different), "cache key omitted output modes");
    const auto reject = [&](auto change, const char *message) {
        auto bad = valid;
        change(bad);
        check(!ir::validate(bad), message);
    };
    reject([](auto &f) { f.module.functions[0].resources.clear(); }, "undeclared buffer read passed validation");
    reject([](auto &f) { f.module.functions[1].resources.clear(); }, "transitive resource omission passed validation");
    reject([](auto &f) { f.module.functions[1].resources.push_back(0); }, "duplicate resource passed validation");
    reject([](auto &f) { f.module.functions[0].resources[0] = 99; }, "invalid resource passed validation");
    reject([](auto &f) { f.blocks[1].statements.push_back(
               {.kind = S::buffer_write, .operands = {2, 3, none, none}, .index = 1}); },
           "undeclared buffer write passed validation");
    reject([](auto &f) { f.module.calls[0].function = 1; }, "recursive retained call passed validation");
    reject([](auto &f) { f.nodes[3].immutable = true; }, "immutable result passed validation");
    reject([](auto &f) { f.blocks[1].statements[0].operands[0] = 2; }, "extra call operand passed validation");
    for (const auto kind : {K::dispatch_id, K::dispatch_size, K::thread_id, K::threadgroup_id,
                            K::threadgroup_size, K::subgroup_size, K::subgroup_lane_id}) {
        reject([&](auto &f) {
            f.nodes.push_back({7, kind, u});
            f.module.calls[0].arguments[0] = 7;
        }, "entry builtin hidden in a forwarded argument passed validation");
    }
    reject([&](auto &f) {
        f.private_allocations.push_back({u, 1u});
        f.nodes[6].kind = K::private_read;
    }, "private read inside a retained body passed validation");
}

void retained_cases(Device &device) {
    retained_ir_validation();
    retained_restrictions();
    retained_policies(device);
    retained_fields(device);
    arithmetic_policy(device);
    retained_aliases(device);
    retained_loop(device);
    retained_groups(device);
}
} // namespace
