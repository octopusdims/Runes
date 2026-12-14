#include "../common/recording.hpp"
#include <runes/runtime/diagnostics.hpp>
#include <runes/ir/passes/aggregate.hpp>
#include "ast/aggregate.hpp"
#include "../common/backend_device.hpp"
#ifdef RUNES_TEST_MSL
#include <runes/codegen/msl.hpp>
#endif
#ifdef RUNES_TEST_SPIRV
#include <runes/codegen/spirv.hpp>
#endif
#include <algorithm>
#include <array>
#include <iostream>

using namespace runes;
namespace {
void check(bool condition, const char *message) {
    if (!condition) {
        throw std::runtime_error{message};
    }
}
template <typename T> T require(std::expected<T, Error> value) {
    if (!value) {
        throw std::runtime_error{value.error().describe()};
    }
    return std::move(*value);
}
void require(std::expected<void, Error> value) {
    if (!value) {
        throw std::runtime_error{value.error().describe()};
    }
}
void call_site_locations() {
    Callable<float(float)> helper = [](Float value) { return value + 1.0f; };
    std::source_location requested;
    Kernel1D explicit_site = [&] {
        requested = std::source_location::current();
        (void)helper.call_at(requested, def(2.0f));
    };
    const auto ordinary_line = __LINE__ + 1;
    Kernel1D ordinary = [&] { (void)helper(def(2.0f)); };
    check(!explicit_site.build_error() && !ordinary.build_error(), "explicit Callable call site failed recording");
    const auto &calls = explicit_site.ast_function().calls;
    check(calls.size() == 1u && calls[0].location.file == requested.file_name() &&
              calls[0].location.line == requested.line() && calls[0].location.column == requested.column() &&
              calls[0].location.function == requested.function_name(),
          "call_at lost the supplied caller location");
    const auto &site = ordinary.ast_function().calls.at(0).location;
    check(site.line == ordinary_line && site.file == __FILE__, "operator() lost its caller location");
    Callable<void()> no_args = [] {};
    Callable<void(float &, float)> update = [](Var<float> &v, Float x) { v += x; };
    unsigned first{}, second{};
    Kernel1D more = [&] {
        Var v = 1.f;
        first = __LINE__ + 1;
        no_args();
        second = __LINE__ + 1;
        update(v, 2.f);
    };
    check(!more.build_error() && more.ast_function().calls.at(0).location.line == first &&
              more.ast_function().calls.at(1).location.line == second,
          "zero and multiple argument calls must report their call sites");
    std::optional<Float> expired;
    Kernel1D owner = [&] { expired.emplace(2.f); };
    const auto invalid_line = __LINE__ + 1;
    Kernel1D invalid = [&] { (void)helper(*expired); };
    check(!owner.build_error() && invalid.build_error() && invalid.build_error()->location.line == invalid_line &&
              invalid.build_error()->location.file == __FILE__,
          "a foreign Callable argument should point to its use in the caller");
    check(runes::tests::executable(explicit_site).nodes.size() == runes::tests::executable(ordinary).nodes.size() &&
              runes::tests::executable(explicit_site).blocks.size() == runes::tests::executable(ordinary).blocks.size(),
          "call_at changed expanded code instead of only source diagnostics");
    const auto &sources = runes::tests::preparation(explicit_site).expansion_sources;
    check(std::any_of(sources.begin(), sources.end(),
                      [&](const auto &source) {
                          return source.call_site.file == requested.file_name() &&
                                 source.call_site.line == requested.line();
                      }),
          "expansion diagnostics lost the explicit call site");
}
void expansion_limit_locations() {
    // A valid depth-64 Callable graph crosses the unchanged limit only when
    // the Kernel adds its outer edge. No million-node IR/driver work is needed.
    const auto requested = std::source_location::current();
    Callable<void()> nested = [] {};
    for (unsigned depth = 0; depth < 64; ++depth) {
        Callable<void()> next = [nested, requested] { nested.call_at(requested); };
        nested = std::move(next);
    }
    check(!nested.build_error(), "depth fixture failed before the Kernel outer call was recorded");
    const auto outer = std::source_location::current();
    Kernel1D kernel = [nested, outer] { nested.call_at(outer); };
    check(kernel.build_error().has_value(), "Callable expansion depth limit was not enforced");
    const auto &error = *kernel.build_error();
    const bool complete =
        error.message.find("call depth greater than 64") != std::string::npos &&
        error.message.find("call to ") != std::string::npos &&
        error.message.find(std::string{outer.file_name()} + ':' + std::to_string(outer.line())) != std::string::npos &&
        error.message.find(std::string{requested.file_name()} + ':' + std::to_string(requested.line())) !=
            std::string::npos &&
        error.location.file == requested.file_name() && error.location.line == requested.line();
    if (!complete)
        throw std::runtime_error{"expansion limit lost its source chain or call_at caller location; actual error:\n" +
                                 error.describe()};
}
template <typename K, typename... A> void dispatch(Device &device, const K &kernel, A &&...arguments) {
    auto pipeline = require(device.compile(kernel));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(std::forward<A>(arguments)...), 1u));
    require(require(device.submit(std::move(commands))).wait());
#ifdef RUNES_TEST_MSL
    require(codegen::compile_msl(runes::tests::executable(kernel)));
#endif
#ifdef RUNES_TEST_SPIRV
    require(codegen::compile_spirv(runes::tests::executable(kernel)));
#endif
}

void lane_and_struct_inputs(Device &device) {
    Callable<float(float)> twice = [](const Float &x) { return x + x; };
    Kernel1D kernel = [twice](BufferWrite<float> output) {
        Var scalar = 2.f;
        Var vector = Float3{3.f};
        auto saved = make_struct(scalar, vector, vector.x, twice(vector.y));
        static_assert(std::same_as<decltype(saved), Struct<float, float3, float, float>>);
        scalar = 8.f;
        vector = Float3{9.f};
        output.write(0u, saved.get<0>());
        output.write(1u, saved.get<1>().z);
        output.write(2u, saved.get<2>());
        output.write(3u, saved.get<3>());
    };
    auto out = device.create_buffer<float>(4u);
    dispatch(device, kernel, out);
    const auto values = require(out.download());
    check(values[0] == 2.f && values[1] == 3.f && values[2] == 3.f && values[3] == 6.f,
          "Callable lane or make_struct variable argument lost its snapshot");
}

void independent_recording(Device &device) {
    int recorded = 0;
    Callable<float(float)> add = [&recorded](Float input) {
        Var<float> value = input;
        ++recorded;
        value.store(value.load() + (2.0f));
        return value.load();
    };
    check(recorded == 1 && !add.build_error(), "Callable was not recorded independently");
    Callable twice = [add](Float value) { return add(value) + add(value); };
    Callable<void(float &, float)> update = [](Var<float> &target, Float value) { target.store(value + 1.0f); };
    Callable<void(float &, float &)> alias = [](Var<float> &a, Var<float> &b) {
        a.store(a.load() + (1.0f));
        b.store(b.load() + (2.0f));
    };
    Kernel1D kernel = [add, twice, update, alias](BufferWrite<float> output) {
        Var<float> x = 3.0f;
        auto saved = add(x.load());
        update(x, x.load());
        output.write(def(0u), saved);
        output.write(def(1u), x.load());
        output.write(def(2u), twice(def(1.0f)));
        alias(x, x);
        output.write(def(3u), x.load());
    };
    check(recorded == 1, "calling a Callable reran its host definition");
    check(kernel.ast_function().calls.size() == 4u, "entry lost its high-level call sites");
    auto output = device.create_buffer<float>(4);
    dispatch(device, kernel, output);
    check(require(output.download()) == std::vector<float>{5, 4, 6, 7},
          "value/reference arguments or nested calls changed values");
}

void lifetime_and_effects(Device &device) {
    auto kernel = [] {
        float bias = 4.0f;
        Callable helper = [&bias](Float value) { return value + bias; };
        return Kernel1D{[helper](BufferWrite<float> output) { output.write(def(0u), helper(def(3.0f))); }};
    }();
    auto value = device.create_buffer<float>(1);
    dispatch(device, kernel, value);
    check(require(value.download())[0] == 7.0f, "recorded Callable retained its host definition lifetime");

    Callable<std::uint32_t(BufferReadWrite<std::uint32_t>)> next = [](BufferReadWrite<std::uint32_t> counter) {
        return counter.atomic_fetch_add(def(0u), 1u);
    };
    Callable<void(std::uint32_t &)> increment = [](Var<std::uint32_t> &value) {
        value.store(value.load() + (1u));
        return_();
        value.store(value.load() + (100u));
    };
    Kernel1D effects = [next, increment](BufferReadWrite<std::uint32_t> counter, BufferWrite<std::uint32_t> output) {
        auto a = next(counter);
        auto b = next(counter);
        output.write(def(0u), a + a + b);
        Var<std::uint32_t> value = 3u;
        increment(value);
        output.write(def(1u), value.load());
    };
    const std::array<std::uint32_t, 1> initial{0};
    auto counter = require(device.create_buffer<std::uint32_t>(std::span{initial}));
    auto output = device.create_buffer<std::uint32_t>(2);
    dispatch(device, effects, counter, output);
    check(require(output.download()) == std::vector<std::uint32_t>{1, 4} && require(counter.download())[0] == 2,
          "call results reevaluated effects or void return escaped its function");
}

void early_return(Device &device) {
    Callable<std::uint32_t(std::uint32_t &, std::uint32_t)> find = [](Var<std::uint32_t> &steps, UInt limit) {
        for_(3u, [&](auto i) {
            for_(4u, [&](auto j) {
                steps.store(steps.load() + (1u));
                if_(j == 0u, [&] { continue_(); });
                if_(j == limit, [&] { return_(i * 10u + j); });
            });
            steps.store(steps.load() + (100u));
        });
        steps.store(steps.load() + (1000u));
        return def(999u);
    };
    Kernel1D kernel = [find](BufferWrite<std::uint32_t> output) {
        Var<std::uint32_t> steps = 0u;
        auto value = find(steps, def(2u));
        output.write(def(0u), value);
        output.write(def(1u), steps.load());
        output.write(def(2u), 17u);
    };
    auto output = device.create_buffer<std::uint32_t>(3);
    dispatch(device, kernel, output);
    check(require(output.download()) == std::vector<std::uint32_t>{2, 3, 17},
          "Callable return failed to leave nested loops or exited its caller");
}

void resources_and_structs(Device &device) {
    using Pair = Struct<float, float>;
    Callable<Pair(BufferRead<float>, std::uint32_t)> load = [](BufferRead<float> input, UInt index) {
        auto value = input.read(index);
        return make_struct(value, value + 1.0f);
    };
    Kernel1D kernel = [load](BufferRead<float> input, BufferWrite<float> output) {
        auto value = load(input, def(0u));
        output.write(def(0u), value.get<0>());
        output.write(def(1u), value.get<1>());
    };
    const std::array<float, 1> values{4};
    auto input = require(device.create_buffer<float>(std::span{values}));
    auto output = device.create_buffer<float>(2);
    dispatch(device, kernel, input, output);
    check(require(output.download()) == std::vector<float>{4, 5}, "resource/Struct Callable failed");
}

Float increment_function(Float value) { return value + 1.0f; }

void wide_signatures(Device &device) {
    Callable<float(float, float, float, float, float, float)> sum = [](Float a, Float b, Float c, Float d, Float e,
                                                                       Float f) { return a + b + c + d + e + f; };
    Callable<float(float)> generic = [](auto value) { return value * 2.0f; };
    Callable pointer = &increment_function;
    using Record = Struct<float, float, float, float, float2, float2x2>;
    Callable<Record(Record)> copy = [](Record value) { dsl::return_at(SourceLocation::current(), value); };
    Kernel1D kernel = [sum, generic, pointer, copy](BufferRead<float2x2> matrix, BufferWrite<float> scalars,
                                                    BufferWrite<float2> vectors, BufferWrite<float2x2> matrices) {
        Var<float> first = 1.0f;
        auto original = make_struct(first.load(), 2.0f, 3.0f, 4.0f, Float2{float2{5.0f, 6.0f}}, matrix.read(0u));
        first.store(99.0f);
        auto result = copy(original);
        scalars.write(def(0u), sum(result.get<0>(), result.get<1>(), result.get<2>(), result.get<3>(), 5.0f, 6.0f));
        scalars.write(def(1u), pointer(generic(result.get<0>())));
        vectors.write(def(0u), result.get<4>());
        matrices.write(def(0u), result.get<5>());
    };
    float2x2 value{};
    value.columns[0] = float2{1.0f, 2.0f};
    value.columns[1] = float2{3.0f, 4.0f};
    const std::array<float2x2, 1> initial{value};
    auto input = require(device.create_buffer<float2x2>(std::span{initial}));
    auto scalars = device.create_buffer<float>(2);
    auto vectors = device.create_buffer<float2>(1);
    auto matrices = device.create_buffer<float2x2>(1);
    dispatch(device, kernel, input, scalars, vectors, matrices);
    check(require(scalars.download()) == std::vector<float>{21.0f, 3.0f},
          "wide/generic/function-pointer signatures or Struct value arguments failed");
    const auto vector = require(vectors.download())[0];
    const auto matrix = require(matrices.download())[0];
    check(vector[0] == 5.0f && vector[1] == 6.0f && matrix.columns[0][0] == 1.0f && matrix.columns[0][1] == 2.0f &&
              matrix.columns[1][0] == 3.0f && matrix.columns[1][1] == 4.0f,
          "multi-result Callable lost vector/matrix fields");
    check(copy.ast_function().formals.size() == 1 && copy.ast_function().return_types.size() == 1 &&
              copy.ast_function().return_types[0].is_aggregate(),
          "source IR did not retain the tuple's complete type");
    const auto lowered = ast::detail::lower_aggregates(copy.ast_ptr());
    check(lowered->formals.size() == 6 && lowered->return_types.size() == 6,
          "shared tuple lowering imposed an operand-count limit");
}

void predicate_calls(Device &device) {
    int definition_recordings = 0;
    int predicate_recordings = 0;
    Callable<bool(std::uint32_t &, std::uint32_t)> predicate = [&definition_recordings](Var<std::uint32_t> &evaluations,
                                                                                        UInt iteration) {
        ++definition_recordings;
        evaluations.store(evaluations.load() + (1u));
        return iteration < 3u;
    };
    Kernel1D kernel = [predicate, &predicate_recordings](BufferWrite<std::uint32_t> output) {
        Var<std::uint32_t> evaluations = 0u;
        Var<std::uint32_t> iteration = 0u;
        Var<std::uint32_t> visited = 0u;
        while_(
            [&] {
                ++predicate_recordings;
                return predicate(evaluations, iteration.load());
            },
            [&] {
                iteration.store(iteration.load() + (1u));
                if_(iteration.load() == 2u, [&] { continue_(); });
                visited.store(visited.load() + (1u));
            });
        output.write(def(0u), evaluations.load());
        output.write(def(1u), iteration.load());
        output.write(def(2u), visited.load());
    };
    check(definition_recordings == 1 && predicate_recordings == 1,
          "while predicate or Callable host definition was recorded repeatedly");
    auto output = device.create_buffer<std::uint32_t>(3);
    dispatch(device, kernel, output);
    check(require(output.download()) == std::vector<std::uint32_t>{4, 3, 2},
          "Callable while predicate did not run N+1 times or continue skipped its evaluation");
}

void capture_order(Device &device) {
    auto first = device.create_buffer<float>(1);
    auto second = device.create_buffer<float>(1);
    require(first.upload_at(0, 2.0f));
    require(second.upload_at(0, 3.0f));
    Callable<float()> inner = [first] { return first->read(0u); };
    Callable<float()> outer = [inner] { return inner(); };
    check(outer.recording().bindings->captures.size() == 1 &&
              outer.recording().bindings->captures[0].owner() == first.state(),
          "Callable did not retain its transitive capture environment");
    Kernel1D kernel = [first, second, outer](BufferWrite<float> output) {
        auto value = outer();
        auto next = second->read(0u);
        first->write(0u, value + next);
        output.write(def(0u), value);
    };
    check(runes::tests::bindings(kernel).size() == 2 && runes::tests::bindings(kernel)[0].resource == first.state() &&
              runes::tests::bindings(kernel)[1].resource == second.state(),
          "captures did not follow nested-call then direct-use order");
    check(runes::tests::bindings(kernel)[0].parameter_index == 1u &&
              runes::tests::bindings(kernel)[1].parameter_index == 2u &&
              runes::tests::bindings(kernel)[0].descriptor.access == runes::ResourceAccess::read_write &&
              runes::tests::bindings(kernel)[1].descriptor.access == runes::ResourceAccess::read,
          "transitive capture merging changed binding order or access requirements");
    check(outer.ast_function().captures[0].descriptor.access == runes::ResourceAccess::read,
          "entry access merging mutated the independently recorded Callable");
    auto output = device.create_buffer<float>(1);
    dispatch(device, kernel, output);
    check(require(first.download_at(0)) == 5.0f && require(output.download_at(0)) == 2.0f,
          "merged captures were bound to the wrong resources");
}

void specialize_recorded_calls(Device &device) {
    auto unused = device.create_buffer<std::uint32_t>(1);
    auto used = device.create_buffer<std::uint32_t>(1);
    require(used.upload_at(0, 19u));
    Callable<std::uint32_t()> expensive = [unused] {
        // This private allocation and transitive capture must never be cloned
        // for the false literal invocation.
        Array<std::uint32_t, 128> scratch;
        scratch.write(0u, unused->read(0u));
        return scratch.read(0u);
    };
    Callable<std::uint32_t(bool)> select = [expensive, used](Bool enabled) {
        Var<std::uint32_t> result = used->read(0u);
        if_(enabled, [&] { result.store(expensive()); });
        return result.load();
    };
    Kernel1D kernel = [select](BufferWrite<std::uint32_t> out) { out.write(0u, select(def(false))); };
    check(runes::tests::entry(kernel).preparation_diagnostics().expanded.nodes == 0 &&
              runes::tests::preparation(kernel).recorded.functions > 1,
          "recording eagerly expanded the call graph");
    auto specialized = require(ir::lower_entry(kernel.ast_ptr(), {.specialize_calls = true}));
    check(specialized.function->private_allocations.empty(), "dead nested call still cloned private storage");
    check(specialized.function->nodes.size() < runes::tests::executable(kernel).nodes.size(),
          "literal call argument did not reduce expansion");
    const auto bindings = runes::tests::bindings(kernel);
    check(specialized.layout.capture_indices.size() == bindings.size(),
          "call pruning changed the public captured binding layout");
    for (unsigned i = 0; i < bindings.size(); ++i)
        check(specialized.layout.capture_indices[i] == bindings[i].parameter_index &&
                  runes::tests::bindings(kernel)[i].resource == bindings[i].resource,
              "call pruning reordered a live capture");
    auto output = device.create_buffer<std::uint32_t>(1);
    dispatch(device, kernel, output);
    check(require(output.download_at(0)) == 19u, "specialized call used the wrong captured binding");

    auto tags = require(device.create_immutable_buffer<std::uint32_t>(std::array{0u, 0u}));
    Kernel1D from_table = [tags, select](BufferWrite<std::uint32_t> out) {
        out.write(dispatch_id().x, select(tags->read(dispatch_id().x) != 0u));
    };
    CompilationDiagnostics table_report;
    auto table_pipeline = require(device.compile(from_table, {.diagnostics = &table_report}));
    check(table_report.preparation.expanded.private_allocations == 0,
          "immutable argument facts arrived only after unreachable call expansion");
    check(runes::tests::entry(from_table).preparation_diagnostics().expanded.nodes == 0,
          "compilation eagerly requested the generic expanded inspection IR");
    auto table_output = device.create_buffer<std::uint32_t>(2);
    CommandEncoder table_commands;
    require(table_commands.dispatch(table_pipeline(table_output), 2u));
    require(require(device.submit(std::move(table_commands))).wait());
    check(require(table_output.download()) == std::vector<std::uint32_t>{19u, 19u},
          "immutable argument propagation changed dynamic index results");
    CompilationDiagnostics generic_report;
    (void)require(device.compile(from_table, {.optimize_ir = false, .diagnostics = &generic_report}));
    check(generic_report.preparation.expanded.private_allocations == 1,
          "disabled optimization did not retain generic recorded calls");

    auto alternatives = require(device.create_immutable_buffer<std::uint32_t>(std::array{2u, 5u, 2u, 5u}));
    Kernel1D finite_dispatch = [alternatives, expensive](BufferWrite<std::uint32_t> out) {
        const auto index = dispatch_id().x;
        const auto tag = alternatives->read(index);
        Var<std::uint32_t> sum = 0u;
        for_(16u, [&](UInt i) { sum.store(sum.load() + i); });
        const auto result = runes::dispatch(
            tag, [] { return UInt{99u}; }, dispatch_case(2u, [] { return UInt{12u}; }),
            dispatch_case(5u, [] { return UInt{15u}; }), dispatch_case(8u, [&] { return expensive(); }));
        out.write(index, result + sum.load() - 120u);
    };
    CompilationDiagnostics finite_report, finite_generic_report;
    const auto finite_pipeline = require(device.compile(finite_dispatch, {.diagnostics = &finite_report}));
    const auto finite_generic =
        require(device.compile(finite_dispatch, {.optimize_ir = false, .diagnostics = &finite_generic_report}));
    check(finite_report.preparation.expanded.private_allocations == 0 &&
              finite_generic_report.preparation.expanded.private_allocations == 1,
          "finite immutable alternatives did not prune an absent candidate before expansion");
    auto finite_output = device.create_buffer<std::uint32_t>(4);
    auto finite_reference = device.create_buffer<std::uint32_t>(4);
    CommandEncoder finite_commands;
    require(finite_commands.dispatch(finite_pipeline(finite_output), 4u));
    require(finite_commands.dispatch(finite_generic(finite_reference), 4u));
    require(require(device.submit(std::move(finite_commands))).wait());
    check(require(finite_output.download()) == std::vector<std::uint32_t>{12u, 15u, 12u, 15u} &&
              require(finite_reference.download()) == require(finite_output.download()),
          "finite dispatch changed dynamic tag selection");

    // The other columns vary, but the low flag bit is set in every row.
    // Prove the predicate before cloning the nested private-storage callee.
    auto records =
        require(device.create_immutable_buffer<uint4>(std::array{uint4{13u, 8u, 20u, 1u}, uint4{19u, 3u, 12u, 5u}}));
    Kernel1D masked = [records, select](BufferWrite<std::uint32_t> out) {
        const auto index = dispatch_id().x;
        const auto record = records->read(index);
        out.write(index, select((extract<3>(record) & 1u) == 0u));
    };
    CompilationDiagnostics masked_report, masked_generic_report;
    const auto masked_pipeline = require(device.compile(masked, {.diagnostics = &masked_report}));
    const auto masked_generic =
        require(device.compile(masked, {.optimize_ir = false, .diagnostics = &masked_generic_report}));
    check(masked_report.preparation.expanded.private_allocations == 0 &&
              masked_generic_report.preparation.expanded.private_allocations == 1,
          "integer mask facts arrived only after unreachable call expansion");
    const auto masked_ir = masked_pipeline.prepared_ir();
    bool anchored_record_read = false;
    for (const auto &block : masked_ir->blocks)
        for (const auto &statement : block.statements)
            if (statement.kind == ir::StatementKind::declare_local && statement.operands[1] != ir::invalid_node) {
                const auto &initializer = masked_ir->node(statement.operands[1]);
                anchored_record_read |=
                    initializer.kind == ir::NodeKind::buffer_read && initializer.type == runes::type_of<uint4>();
            }
    check(anchored_record_read, "integer predicate pruning removed its bounds-checking table snapshot");
    auto masked_output = device.create_buffer<std::uint32_t>(2);
    auto masked_reference = device.create_buffer<std::uint32_t>(2);
    CommandEncoder masked_commands;
    require(masked_commands.dispatch(masked_pipeline(masked_output), 2u));
    require(masked_commands.dispatch(masked_generic(masked_reference), 2u));
    require(require(device.submit(std::move(masked_commands))).wait());
    check(require(masked_output.download()) == std::vector<std::uint32_t>{19u, 19u} &&
              require(masked_reference.download()) == require(masked_output.download()),
          "masked integer facts changed dynamic table indexing");

    Kernel1D computed_dispatch = [alternatives, expensive](BufferWrite<std::uint32_t> out) {
        const auto index = dispatch_id().x;
        const auto tag = (alternatives->read(index) * 3u + 1u) & 7u;
        out.write(index,
                  runes::dispatch(
                      tag, [] { return UInt{99u}; }, dispatch_case(7u, [] { return UInt{12u}; }),
                      dispatch_case(0u, [] { return UInt{15u}; }), dispatch_case(8u, [&] { return expensive(); })));
    };
    CompilationDiagnostics computed_report;
    const auto computed_pipeline = require(device.compile(computed_dispatch, {.diagnostics = &computed_report}));
    check(computed_report.preparation.expanded.private_allocations == 0,
          "computed integer alternatives did not prune an absent call candidate");
    CommandEncoder computed_commands;
    require(computed_commands.dispatch(computed_pipeline(finite_output), 4u));
    require(require(device.submit(std::move(computed_commands))).wait());
    check(require(finite_output.download()) == std::vector<std::uint32_t>{12u, 15u, 12u, 15u},
          "computed integer alternatives changed dispatch results");

    // A possible integer error must not become proof that a call is unreachable.
    // Inspect expansion only: division by zero is not executed by this test.
    auto divisors = require(device.create_immutable_buffer<std::uint32_t>(std::array{0u, 2u}));
    Kernel1D trapping_bound = [divisors, expensive](BufferWrite<std::uint32_t> out) {
        const auto divisor = divisors->read(dispatch_id().x);
        if_(4u / divisor == 9u, [&] { out.write(0u, expensive()); });
    };
    const auto divisor_layout = runes::tests::bindings(trapping_bound);
    ir::ImmutableBufferFacts divisor_facts{.parameter_index = divisor_layout[0].parameter_index,
                                           .type = runes::type_of<std::uint32_t>(),
                                           .count = 2,
                                           .words = {0u, 2u}};
    const auto trapping_expansion = require(ir::lower_entry(
        trapping_bound.ast_ptr(), {.specialize_calls = true, .immutable_buffers = std::span{&divisor_facts, 1}}));
    check(trapping_expansion.function->private_allocations.size() == 1,
          "potential integer division error was used to prune a recorded call");

    std::array<std::uint32_t, 16> left_values;
    for (unsigned i = 0; i < left_values.size(); ++i) left_values[i] = i;
    auto left = require(device.create_immutable_buffer<std::uint32_t>(left_values));
    for (const auto count : {16u, 17u}) {
        std::vector<std::uint32_t> right_values(count);
        for (unsigned i = 0; i < count; ++i) right_values[i] = i;
        auto right = require(device.create_immutable_buffer<std::uint32_t>(right_values));
        Kernel1D pair_budget = [left, right, expensive](BufferWrite<std::uint32_t> out) {
            const auto a = left->read(dispatch_id().x);
            const auto b = right->read(dispatch_id().y);
            if_(a + b == 5000u, [&] { out.write(0u, expensive()); });
        };
        CompilationDiagnostics budget_report;
        (void)require(device.compile(pair_budget, {.diagnostics = &budget_report}));
        check(budget_report.preparation.expanded.private_allocations == (count == 17u ? 1u : 0u),
              "pre-expansion integer propagation did not respect its operand-pair budget");
    }

    for (const auto count : {64u, 65u}) {
        std::vector<std::uint32_t> tags_with_tail(count);
        for (unsigned i = 0; i < count; ++i) tags_with_tail[i] = i;
        auto bounded = require(device.create_immutable_buffer<std::uint32_t>(tags_with_tail));
        Kernel1D tail = [bounded, expensive](BufferWrite<std::uint32_t> out) {
            if_(bounded->read(dispatch_id().x) == 64u, [&] { out.write(0u, expensive()); });
        };
        CompilationDiagnostics tail_report;
        (void)require(device.compile(tail, {.diagnostics = &tail_report}));
        check(tail_report.preparation.expanded.private_allocations == (count == 65u ? 1u : 0u),
              "integer-domain cap discarded a reachable tail candidate");
    }

    auto floats = require(device.create_immutable_buffer<float>(std::array{1.f, 2.f}));
    Kernel1D float_conversion = [floats, expensive](BufferWrite<std::uint32_t> out) {
        const auto tag = cast<std::uint32_t>(floats->read(dispatch_id().x));
        if_(tag == 4u, [&] { out.write(0u, expensive()); });
    };
    CompilationDiagnostics float_conversion_report;
    (void)require(device.compile(float_conversion, {.diagnostics = &float_conversion_report}));
    check(float_conversion_report.preparation.expanded.private_allocations == 1,
          "integer-only pre-expansion propagation inferred a floating conversion");

    // Argument facts select reachable calls without substituting runtime values.
    // Turning either integer argument into a literal here would expose the
    // callee's underflow to backend constant folding before the shared analysis.
    auto integer_inputs = require(device.create_immutable_buffer<uint2>(std::array{uint2{1u, 0x00800000u}}));
    Callable<float(std::uint32_t)> numeric_underflow = [](UInt value) {
        return ((cast<float>(value) * 0x1p-126f) * .5f) * 0x1p100f;
    };
    Callable<float(std::uint32_t)> bit_underflow = [](UInt value) { return (bitcast<float>(value) * .5f) * 0x1p100f; };
    Kernel1D floating_consumers = [integer_inputs, numeric_underflow, bit_underflow](BufferWrite<uint2> out) {
        const auto row = integer_inputs->read(dispatch_id().x);
        out.write(dispatch_id().x, make_uint2(bitcast<std::uint32_t>(numeric_underflow(extract<0>(row))),
                                              bitcast<std::uint32_t>(bit_underflow(extract<1>(row)))));
    };
    const auto integer_layout = runes::tests::bindings(floating_consumers);
    const ir::ImmutableBufferFacts integer_facts{.parameter_index = integer_layout[0].parameter_index,
                                                 .type = runes::type_of<uint2>(),
                                                 .count = 1,
                                                 .words = {1u, 0x00800000u}};
    const auto floating_expansion = require(ir::lower_entry(
        floating_consumers.ast_ptr(), {.specialize_calls = true, .immutable_buffers = std::span{&integer_facts, 1}}));
    const auto floating_generic = require(ir::lower_entry(floating_consumers.ast_ptr(), {.specialize_calls = false}));
    check(ir::stable_hash(*floating_expansion.function) == ir::stable_hash(*floating_generic.function),
          "argument propagation materialized an integer fact consumed by floating arithmetic");
    const auto floating_pipeline = require(device.compile(floating_consumers));
    const auto floating_reference = require(device.compile(floating_consumers, {.optimize_ir = false}));
    auto floating_output = device.create_buffer<uint2>(1);
    auto floating_reference_output = device.create_buffer<uint2>(1);
    CommandEncoder floating_commands;
    require(floating_commands.dispatch(floating_pipeline(floating_output), 1u));
    require(floating_commands.dispatch(floating_reference(floating_reference_output), 1u));
    require(require(device.submit(std::move(floating_commands))).wait());
    check(require(floating_output.download()) == require(floating_reference_output.download()),
          "integer call arguments changed runtime floating underflow");

    Callable<void(std::uint32_t &)> set = [](Var<std::uint32_t> &value) { value.store(7u); };
    Kernel1D snapshot = [set](BufferWrite<std::uint32_t> out) {
        Var<std::uint32_t> state = 3u;
        const auto saved = state.load();
        set(state);
        if_else(saved == 3u, [&] { out.write(0u, state.load()); }, [&] { out.write(0u, 99u); });
        for_(2u, [&](UInt i) { if_(state.load() == 7u, [&] { state.store(i); }); });
        out.write(1u, state.load());
    };
    auto values = device.create_buffer<std::uint32_t>(2);
    dispatch(device, snapshot, values);
    check(require(values.download()) == std::vector<std::uint32_t>{7u, 0u},
          "call specialization changed a snapshot, reference write or loop backedge");

    Kernel1D boolean_words = [expensive](BufferWrite<std::uint32_t> out) {
        const Bool saved = true;
        if_(saved == def(true), [&] { out.write(0u, expensive()); });
    };
    auto boolean_graph = std::make_shared<ast::Function>(boolean_words.ast_function());
    auto boolean_body = boolean_graph;
    bool changed = false;
    for (auto &node : boolean_body->nodes)
        if (!changed && node.kind == ast::ExpressionKind::constant && node.type.is_bool() && node.immediate[0]) {
            node.immediate[0] = 2u; // Every nonzero boolean word denotes true.
            changed = true;
        }
    auto boolean_expanded = require(ir::lower_entry(boolean_graph, {.specialize_calls = true}));
    check(changed && boolean_expanded.function->private_allocations.size() == 1,
          "call specialization compared boolean words instead of their truth values");
}

void source_resource_contracts() {
    Callable<void(BufferReadWrite<std::uint32_t>)> writer = [](BufferReadWrite<std::uint32_t> data) {
        data.write(def(0u), 7u);
    };
    Kernel1D entry = [writer](BufferReadWrite<std::uint32_t> data) { writer(data); };
    const auto corrupt_writer = [&](auto &&change) {
        auto graph = std::make_shared<ast::Function>(writer.ast_function());
        auto body = graph;
        change(*body);
        return graph;
    };

    auto readonly_writer =
        corrupt_writer([](ast::Function &body) { body.parameters[0].access = runes::ResourceAccess::read; });
    check(!ast::validate(*readonly_writer), "Callable source accepted a write through its read-only formal");
    auto readonly_entry = std::make_shared<ast::Function>(entry.ast_function());
    readonly_entry->calls[0].callee = readonly_writer;
    check(!ir::lower_entry(readonly_entry), "writable actual argument concealed a read-only Callable source violation");

    auto invalid_index = corrupt_writer([](ast::Function &body) {
        for (auto &block : body.blocks) {
            for (auto &statement : block.statements) {
                if (statement.kind == ast::StatementKind::buffer_write) {
                    statement.index = static_cast<std::uint32_t>(body.parameters.size());
                }
            }
        }
    });
    check(!ast::validate(*invalid_index), "Callable source accepted an out-of-range resource parameter");
    auto invalid_kind = corrupt_writer([](ast::Function &body) {
        body.parameters[0].kind = runes::ParameterKind::uniform;
        body.parameters[0].access = runes::ResourceAccess::read;
    });
    check(!ast::validate(*invalid_kind), "Callable source accepted a buffer write to a uniform parameter");

    Callable<std::uint32_t()> first = [] {
        Array<std::uint32_t, 1> data;
        data.write(def(0u), 1u);
        return data.read(def(0u));
    };
    Callable<std::uint32_t()> second = [] {
        Array<std::uint32_t, 1> data;
        data.write(def(0u), 2u);
        return data.read(def(0u));
    };
    Kernel1D arrays = [first, second](BufferWrite<std::uint32_t> output) {
        auto a = first();
        auto b = second();
        output.write(def(0u), a + b);
    };
    auto bad_first = std::make_shared<ast::Function>(first.ast_function());
    auto first_body = bad_first;
    for (auto &node : first_body->nodes) {
        if (node.kind == ast::ExpressionKind::private_read) {
            node.index = static_cast<std::uint32_t>(first_body->private_allocations.size());
        }
    }
    check(!ast::validate(*bad_first), "Callable source accepted a private allocation outside its own function");
    auto bad_arrays = std::make_shared<ast::Function>(arrays.ast_function());
    bad_arrays->calls[0].callee = bad_first;
    check(!ir::lower_entry(bad_arrays), "later callee allocation concealed a source allocation remapping error");
}

void ast_payload_contracts() {
    Callable<void(std::uint32_t &)> increment = [](Var<std::uint32_t> &value) { value += 1u; };
    Callable<void(std::uint32_t &, bool)> branch = [increment](Var<std::uint32_t> &value, Bool condition) {
        if_else(
            condition,
            [&] {
                increment(value);
                return_();
            },
            [&] {
                increment(value);
                return_();
            });
    };
    Kernel1D entry = [branch](BufferWrite<std::uint32_t> output) {
        Var<std::uint32_t> value = 0u;
        for (unsigned i = 0; i < 128; ++i) branch(value, def(i % 2 == 0));
        output.write(0u, value.load());
    };
    const auto reverse_payloads = [](ast::Function &function) {
        std::reverse(function.calls.begin(), function.calls.end());
        std::reverse(function.returns.begin(), function.returns.end());
        for (auto &block : function.blocks)
            for (auto &statement : block.statements) {
                if (statement.kind == ast::StatementKind::call)
                    statement.index = static_cast<unsigned>(function.calls.size() - 1 - statement.index);
                if (statement.kind == ast::StatementKind::return_values)
                    statement.index = static_cast<unsigned>(function.returns.size() - 1 - statement.index);
            }
    };
    auto shuffled_branch = std::make_shared<ast::Function>(branch.ast_function());
    reverse_payloads(*shuffled_branch);
    auto shuffled_entry = std::make_shared<ast::Function>(entry.ast_function());
    reverse_payloads(*shuffled_entry);
    for (auto &call : shuffled_entry->calls) call.callee = shuffled_branch;
    require(ast::validate(*shuffled_entry));
    const auto original = require(ir::lower_entry(entry.ast_ptr()));
    const auto shuffled = require(ir::lower_entry(shuffled_entry));
    check(ir::stable_hash(*original.function) == ir::stable_hash(*shuffled.function),
          "payload storage order changed structured execution order");
    const SourceLocation location{.file = "invalid-payload", .line = 42};
    const auto reject = [&](auto mutate, const char *message, bool located) {
        auto graph = branch.ast_function();
        mutate(graph);
        const auto result = ast::validate(graph);
        check(!result && result.error().code == ErrorCode::invalid_program && result.error().message == message,
              "malformed direct call/return payload diagnostic changed");
        if (located)
            check(result.error().location.file == location.file && result.error().location.line == location.line,
                  "invalid payload lost its statement source location");
    };
    reject([](auto &graph) { graph.calls.push_back(graph.calls.front()); }, "call/return payload has no statement",
           false);
    reject([](auto &graph) { graph.returns.push_back(graph.returns.front()); }, "call/return payload has no statement",
           false);
    for (auto kind : {ast::StatementKind::call, ast::StatementKind::return_values}) {
        reject(
            [&](auto &graph) {
                for (auto &block : graph.blocks)
                    for (const auto &statement : block.statements)
                        if (statement.kind == kind) {
                            auto duplicate = statement;
                            duplicate.location = location;
                            block.statements.push_back(duplicate);
                            return;
                        }
            },
            "call/return payload is used more than once", true);
        reject(
            [&](auto &graph) {
                for (auto &block : graph.blocks)
                    for (auto &statement : block.statements)
                        if (statement.kind == kind) {
                            statement.index = ~0u;
                            statement.location = location;
                            return;
                        }
            },
            kind == ast::StatementKind::call ? "call statement has an invalid payload"
                                             : "return statement has an invalid payload",
            true);
    }
    reject(
        [](auto &graph) {
            for (auto &block : graph.blocks)
                for (auto &statement : block.statements)
                    if (statement.kind == ast::StatementKind::call) {
                        statement.kind = ast::StatementKind::barrier;
                        return;
                    }
        },
        "call/return payload has no statement", false);
}

void lazy_compilation(Device &device) {
    const std::array data{19u};
    const auto input = require(device.create_immutable_buffer<unsigned>(data));
    Callable<unsigned()> helper = [input] { return input->read(0u); };
    Kernel1D kernel = [helper](BufferWrite<unsigned> out) { out.write(0u, helper()); };
    auto inspected = require(Kernel::create(kernel.recording()));
    check(!kernel.build_error() && inspected.preparation_diagnostics().expanded.nodes == 0 &&
              inspected.captures().size() == 1,
          "recording expanded calls or lost transitive captures");
    auto output = device.create_buffer<unsigned>(1);
    CompilationDiagnostics report;
    const auto pipeline = require(device.compile(kernel, {.diagnostics = &report}));
    check(inspected.preparation_diagnostics().expanded.nodes == 0 && report.preparation.expanded.nodes > 0,
          "compilation requested the separate generic inspection expansion");
    CommandEncoder commands;
    require(commands.dispatch(pipeline(output), 1u));
    require(require(device.submit(std::move(commands))).wait());
    check(require(output.download_at(0)) == 19u, "lazy compilation lost a captured resource");
    const auto &executable = inspected.ir_function();
    require(ir::validate(executable));
#ifdef RUNES_TEST_MSL
    require(codegen::compile_msl(executable));
#endif
    check(inspected.preparation_diagnostics().expanded.nodes > 0, "inspection did not finalize executable IR");
}

void diagnostics() {
    Callable<void()> zero_step = [] { for_(0u, 4u, 0u, [](UInt) {}); };
    check(zero_step.build_error() && zero_step.build_error()->code == ErrorCode::invalid_control_flow &&
              !zero_step.build_error()->location.file.empty(),
          "invalid loop step was not diagnosed during Callable construction");
    Callable<float4(TextureRead<float4>, SamplerRef)> explicit_lod = [](TextureRead<float4> image, SamplerRef sampler) {
        return image.sample_level(sampler, dsl::make_float2(0.f, 0.f), 1.f);
    };
    check(!explicit_lod.build_error(), "Callable rejected a nonzero LOD");
    Callable<float(float)> missing = [](Float value) { if_(value > 0.0f, [&] { return_(value); }); };
    check(missing.build_error().has_value(), "non-void Callable accepted a missing return path");
    Callable<void()> wrong = [] { return_(def(1.0f)); };
    check(wrong.build_error().has_value(), "void Callable accepted a value return");
    Callable<float()> escaped = [] {
        std::optional<Value<float>> value;
        if_(def(false), [&] {
            Float local = def(1.0f) + 0.0f;
            value.emplace(local);
        });
        return *value;
    };
    check(escaped.build_error().has_value(), "Callable-local escape was not diagnosed during independent recording");
    Callable<float()> unreachable = [] {
        loop_([&] {
            break_();
            return_(def(1.0f));
        });
    };
    check(unreachable.build_error().has_value(), "unreachable return concealed a missing return path");
    bool foreign_rejected = false;
    Kernel1D foreign_capture = [&foreign_rejected] {
        Float local = 1.0f;
        Callable<float()> helper = [&local] { return local + 1.0f; };
        foreign_rejected = helper.build_error().has_value();
    };
    check(!foreign_capture.build_error() && foreign_rejected,
          "Callable accepted a Var captured from another recording context");
    Callable<float(float)> borrowed = [](const Float &value) { return value + 1.0f; };
    check(!borrowed.build_error() && borrowed.ast_function().formals[0].mode == ast::PassingMode::value,
          "const Value reference did not remain a by-value Callable formal");
    Callable<float(float)> valid = [](Float value) { return value; };
    auto graph = std::make_shared<ast::Function>(valid.ast_function());
    const auto result = static_cast<ast::ExprId>(graph->nodes.size());
    graph->nodes.push_back({.id = result, .kind = ast::ExpressionKind::local, .type = runes::type_of<float>()});
    graph->blocks[0].statements.push_back({.kind = ast::StatementKind::call, .index = 0});
    graph->calls.push_back({graph, {{ast::PassingMode::value, graph->formals[0].node, 0}}, {result}, {}, {}});
    check(!ast::validate(*graph), "recursive Callable graph was accepted");
    graph->calls.clear(); // release the deliberately malformed test cycle
}
} // namespace

#include "retained_cases.hpp"

int main(int argc, char **argv) {
    try {
        auto selected = tests::create_device(argc > 1 ? argv[1] : "");
        if (!selected) {
            std::cerr << selected.error().describe() << '\n';
            return selected.error().code == ErrorCode::backend_unavailable ? 77 : 1;
        }
        source_resource_contracts();
        ast_payload_contracts();
        call_site_locations();
        expansion_limit_locations();
        diagnostics();
        retained_cases(*selected);
        lane_and_struct_inputs(*selected);
        independent_recording(*selected);
        early_return(*selected);
        lifetime_and_effects(*selected);
        resources_and_structs(*selected);
        wide_signatures(*selected);
        predicate_calls(*selected);
        capture_order(*selected);
        lazy_compilation(*selected);
        specialize_recorded_calls(*selected);
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
