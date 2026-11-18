#include "../common/recording.hpp"
#ifdef RUNES_TEST_MSL_GRAPHICS
#include <runes/codegen/msl_graphics.hpp>
#endif
#include "../common/backend_device.hpp"
#include "ir/evaluation_cache.hpp"
#ifdef RUNES_TEST_MSL
#include <runes/codegen/msl.hpp>
#endif
#ifdef RUNES_TEST_SPIRV
#include <runes/codegen/spirv.hpp>
#endif
#ifdef RUNES_TEST_MSL_GRAPHICS
#include <runes/graphics.hpp>
#endif
#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>

using namespace runes;
namespace {
void check(bool condition, const char *message) {
    if (!condition) { throw std::runtime_error{message}; }
}
template<typename T> T require(std::expected<T, Error> result) {
    if (!result) { throw std::runtime_error{result.error().describe()}; }
    return std::move(*result);
}
void require(std::expected<void, Error> result) {
    if (!result) { throw std::runtime_error{result.error().describe()}; }
}

void invalid_scopes() {
    Kernel1D branch = [](BufferWrite<std::uint32_t> output) {
        std::optional<Value<std::uint32_t>> escaped;
        if_(def(false), [&] { UInt value = def(7u) + 0u; escaped.emplace(value); });
        output.write(def(0u), *escaped);
    };
    check(branch.build_error().has_value(), "branch-local expression escaped validation");
    check(!ir::lower_entry(branch.ast_ptr()), "AST lowering accepted a branch-local escape");
    const auto escaped_ir = runes::tests::ir_fixture(branch.ast_function());
#ifdef RUNES_TEST_MSL
    check(!codegen::compile_msl(escaped_ir), "MSL accepted a branch-local escape");
#endif
#ifdef RUNES_TEST_SPIRV
    check(!codegen::compile_spirv(escaped_ir), "SPIR-V accepted a branch-local escape");
#endif
    Kernel1D loop = [](BufferWrite<std::uint32_t> output) {
        std::optional<Value<std::uint32_t>> escaped;
        for_(2u, [&](auto index) { escaped.emplace(index); });
        output.write(def(0u), *escaped);
    };
    check(loop.build_error().has_value(), "loop induction escaped its scope");
    // An explicit load anchors a snapshot; arithmetic anchors its result.
    // Exercise index/result construction orders without relying on argument evaluation order.
    for (bool index_first : {true, false}) {
        Kernel1D valid = [index_first](BufferWrite<std::uint32_t> output) {
            Var<std::uint32_t> storage = 1u;
            const auto value = storage.load();
            if (index_first) {
                auto index = def(0u);
                auto result = value + 2u;
                output.write(index, result);
            } else {
                auto result = value + 2u;
                auto index = def(0u);
                output.write(index, result);
            }
        };
        check(!valid.build_error(), "use-before-declaration source kernel is invalid");
        require(ir::validate(runes::tests::executable(valid)));
        auto early = runes::tests::executable(valid);
        const auto addition = std::find_if(early.nodes.begin(), early.nodes.end(), [](const auto &node) {
            return node.kind == ir::NodeKind::binary && node.binary == runes::BinaryOp::add;
        });
        check(addition != early.nodes.end(), "source kernel did not record the addition");
        const auto addition_id = addition->id;
        const auto value_id = addition->operands[0];
        check(early.node(value_id).kind == ir::NodeKind::local,
              "addition does not depend on the source local");
        auto &statements = early.block(early.entry_block).statements;
        const auto declaration = std::find_if(statements.begin(), statements.end(), [value_id](const auto &statement) {
            return statement.kind == ir::StatementKind::declare_local && statement.operands[0] == value_id;
        });
        const auto use = std::find_if(statements.begin(), statements.end(), [addition_id](const auto &statement) {
            return statement.kind == ir::StatementKind::declare_local && statement.operands[1] == addition_id;
        });
        check(declaration != statements.end() && use != statements.end() && declaration < use,
              "source kernel did not declare the local before its dependent initializer");
        std::iter_swap(declaration, use);
        const auto invalid = ir::validate(early);
        check(!invalid && invalid.error().code == ErrorCode::invalid_program &&
                  invalid.error().node_id == value_id,
              "use before declaration did not reject the expected local");
#ifdef RUNES_TEST_MSL
        check(!codegen::compile_msl(early), "MSL accepted a use before declaration");
#endif
#ifdef RUNES_TEST_SPIRV
        check(!codegen::compile_spirv(early), "SPIR-V accepted a use before declaration");
#endif
        auto cycle = runes::tests::executable(valid);
        cycle.node(addition_id).operands[0] = addition_id;
        check(!ir::validate(cycle), "expression cycle escaped validation");
    }
}

void entry_returns() {
    Kernel1D valued_return = [] { return_(def(7u)); };
    check(valued_return.build_error().has_value(), "entry accepted a return value");
    check(!ir::lower_entry(valued_return.ast_ptr()), "AST lowering accepted an entry return value");
#ifdef RUNES_TEST_MSL
    check(!codegen::compile_msl(runes::tests::ir_fixture(valued_return.ast_function())),
          "MSL accepted a return value from a void entry");
#endif
    for (const auto entry : {runes::EntryKind::compute, runes::EntryKind::vertex, runes::EntryKind::fragment}) {
        auto function = runes::tests::ir_fixture(valued_return.ast_function());
        function.entry = entry;
        function.dimensions = entry == runes::EntryKind::compute ? 1u : 0u;
        const auto invalid = ir::validate(function);
        check(!invalid && invalid.error().code == ErrorCode::type_mismatch,
              "entry return value escaped IR validation");
#ifdef RUNES_TEST_SPIRV
        check(!codegen::compile_spirv(function), "SPIR-V accepted an entry return value");
#endif
        auto &statements = function.blocks[function.entry_block].statements;
        const auto returned = std::find_if(statements.begin(), statements.end(), [](const auto &statement) {
            return statement.kind == ir::StatementKind::return_;
        });
        check(returned != statements.end(), "valued return was not recorded");
        returned->operands[0] = ir::invalid_node;
        require(ir::validate(function));
#ifdef RUNES_TEST_SPIRV
        require(codegen::compile_spirv(function));
#endif
    }
    Kernel1D void_return = [] { return_(); };
    check(!void_return.build_error(), "void entry return was rejected");
#ifdef RUNES_TEST_MSL
    require(codegen::compile_msl(runes::tests::executable(void_return)));
#endif
}

void expression_cache_reuse() {
    ir::detail::EvaluationCache<std::uint32_t> cache;
    std::uint32_t reads = 0u, input = 3u;
    const auto read = [&] { ++reads; return input; };
    const auto twice = [&] {
        const auto lhs = cache.evaluate(0u, read);
        return lhs + cache.evaluate(0u, read);
    };
    check(cache.evaluate(100u, twice) == 6u && reads == 1u,
          "shared node was evaluated more than once in an expression");
    input = 5u;
    check(cache.evaluate(1u, read) == 5u && reads == 2u,
          "a different expression reused a previous cache entry");
    check(cache.evaluate(100u, twice) == 10u && reads == 3u,
          "cache retained a mutable read across expressions");
    try {
        cache.evaluate(200u, [&]() -> std::uint32_t {
            (void)cache.evaluate(0u, read);
            throw std::runtime_error{"evaluation failed"};
        });
    } catch (const std::runtime_error &) {}
    input = 7u;
    check(cache.evaluate(100u, twice) == 14u && reads == 5u,
          "failed evaluation left the expression cache active");
}

void shared_expressions(Device &device) {
    for (int depth : {8, 12, 18}) {
        Kernel1D kernel = [depth](BufferRead<float> input, BufferWrite<float> output) {
            Var<float> value = input.read(0u);
            for (int i = 0; i < depth; ++i) { value.store(value.load() + value.load()); }
            output.write(def(0u), value.load());
        };
        const auto nodes = runes::tests::executable(kernel).nodes.size();
        std::cout << "DAG depth=" << depth << " nodes=" << nodes;
#ifdef RUNES_TEST_MSL
        auto msl = require(codegen::compile_msl(runes::tests::executable(kernel)));
        check(msl.source.size() < nodes * 512 + 2048, "MSL expanded a shared DAG exponentially");
        std::cout << " MSL_bytes=" << msl.source.size();
#endif
#ifdef RUNES_TEST_SPIRV
        auto spirv = require(codegen::compile_spirv(runes::tests::executable(kernel)));
        check(spirv.words.size() < nodes * 128 + 1024, "SPIR-V expanded a shared DAG exponentially");
        std::cout << " SPIRV_words=" << spirv.words.size();
#endif
        std::cout << '\n';
        const std::array<float, 1> values{1.0f};
        auto input = require(device.create_buffer<float>(std::span{values}));
        auto output = device.create_buffer<float>(1);
        auto pipeline = require(device.compile(kernel));
        CommandEncoder commands;
        require(commands.dispatch(pipeline(input, output), 1u));
        require(require(device.submit(std::move(commands))).wait());
        check(require(output.download())[0] == std::ldexp(1.0f, depth), "shared expression result changed");
    }
}

void snapshot_evaluation(Device &device) {
    Kernel1D kernel = [](BufferReadWrite<std::uint32_t> memory, BufferWrite<std::uint32_t> output) {
        memory.write(def(0u), 2u);
        const auto read = memory.read(0u);
        const auto twice = read + read;
        memory.write(def(0u), 3u);
        output.write(def(0u), twice);
        memory.write(def(0u), 5u);
        output.write(def(1u), twice);
        Var<std::uint32_t> index = 0u, sum = 0u;
        while_([&] { return index.load() < 5u; }, [&] {
            index.store(index.load() + (1u));
            if_(index.load() == 2u, [&] { continue_(); });
            sum.store(sum.load() + (index.load()));
        });
        output.write(def(2u), sum.load());
        output.write(def(3u), memory.read(0u) * 2u);
    };
    auto memory = device.create_buffer<std::uint32_t>(1);
    auto output = device.create_buffer<std::uint32_t>(4);
    auto pipeline = require(device.compile(kernel));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(memory, output), 1u));
    require(require(device.submit(std::move(commands))).wait());
    check(require(output.download()) == std::vector<std::uint32_t>{4u, 4u, 13u, 10u},
          "saved reads changed after writes, or loop predicates stopped refreshing");
}

#ifdef RUNES_TEST_MSL_GRAPHICS
void raster_expressions() {
    using namespace runes::graphics;
    using Empty = StageIO<>;
    auto vertex = make_vertex_shader<Empty, StageIO<Position>>(
        [](VertexInput<Empty>, VertexOutput<StageIO<Position>> output) {
            Var<float4> value = float4{1.0f, 1.0f, 1.0f, 1.0f};
            for (int i = 0; i < 18; ++i) { value.store(value.load() + value.load()); }
            output.position(value.load());
        });
    using Colors = StageIO<Color<0, float4>>;
    auto fragment = make_fragment_shader<Empty, Colors>(
        [](FragmentInput<Empty>, FragmentOutput<Colors> output) { output.color(float4{1, 0, 0, 1}); });
    auto msl = require(codegen::compile_graphics_msl(runes::tests::executable(vertex),
                                                     runes::tests::executable(fragment), VertexLayout{sizeof(float4)}));
    check(msl.source.size() < 20000, "raster MSL expanded a shared DAG exponentially");
}
#endif
} // namespace

int main(int argc, char **argv) {
    try {
        auto selected = tests::create_device(argc > 1 ? argv[1] : "");
        if (!selected) {
            std::cerr << selected.error().describe() << '\n';
            return selected.error().code == ErrorCode::backend_unavailable ? 77 : 1;
        }
        invalid_scopes();
        entry_returns();
        expression_cache_reuse();
        shared_expressions(*selected);
        snapshot_evaluation(*selected);
#ifdef RUNES_TEST_MSL_GRAPHICS
        raster_expressions();
#endif
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
