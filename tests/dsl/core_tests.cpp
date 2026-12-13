#include "../common/recording.hpp"
#ifdef RUNES_TEST_MSL
#include <runes/codegen/msl.hpp>
#endif
#include <runes/backends/interpreter.hpp>

#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <span>
#include <string>

using namespace runes;

namespace {

int failures = 0;

void check(bool condition, const char *message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
        ++failures;
    }
}

template<typename T>
T require(std::expected<T, Error> result, const char *operation) {
    if (!result) {
        std::cerr << "FAIL: " << operation << ": " << result.error().describe() << '\n';
        ++failures;
        return {};
    }
    return std::move(*result);
}

void require(std::expected<void, Error> result, const char *operation) {
    if (!result) {
        std::cerr << "FAIL: " << operation << ": " << result.error().describe() << '\n';
        ++failures;
    }
}

template<typename Pipeline, typename... Resources>
void run_1d(Device &device, Pipeline &pipeline, std::uint32_t count,
            Resources &...resources) {
    CommandEncoder encoder;
    require(encoder.dispatch(pipeline(resources...), count), "record dispatch");
    auto submission = require(device.submit(std::move(encoder)), "submit");
    require(submission.wait(), "wait");
}

void expression_and_control_flow() {
    Kernel1D kernel = [](BufferRead<float> a, BufferRead<float> b,
                         BufferWrite<float> output) {
        const auto i = dispatch_id().x;
        if_(i < output.size(), [&] {
            Var<float> value = a.read(i) * b.read(i) + 1.0f;
            for_(0u, 2u, [&](auto j) {
                (void)j;
                value.store(value.load() + (0.0f));
            });
            output.write(i, value.load());
        });
    };

    const auto dump = runes::tests::dump_executable(kernel);
    check(dump.find("binary") != std::string::npos, "recorded arithmetic in IR");
    check(dump.find("if") != std::string::npos, "recorded if in IR");
    check(dump.find("for") != std::string::npos, "recorded for in IR");
#ifdef RUNES_TEST_MSL
    auto msl = codegen::generate_msl(runes::tests::executable(kernel));
    check(msl.has_value() && msl->find("kernel void") != std::string::npos,
          "generated compute MSL");
#endif
}

#ifdef RUNES_TEST_MSL
void msl_expression_evaluation_scope() {
    using namespace ir;
    const auto type = type_of<std::uint32_t>();
    Function function;
    function.parameters = {{"input", ParameterKind::buffer, type, ResourceAccess::read},
                           {"output", ParameterKind::buffer, type, ResourceAccess::write}};
    function.nodes = {
        {.id = 0, .kind = NodeKind::constant, .type = type, .immediate = {0}},
        {.id = 1, .kind = NodeKind::constant, .type = type, .immediate = {1}},
        {.id = 2, .kind = NodeKind::local, .type = type},
        {.id = 3,
         .kind = NodeKind::buffer_read,
         .type = type,
         .operands = {2, invalid_node, invalid_node, invalid_node}},
        {.id = 4, .kind = NodeKind::binary, .type = type, .operands = {3, 3, invalid_node, invalid_node}}};
    // Each sum shares one read, but the second sum must read the updated index.
    function.blocks = {
        {.id = 0,
         .statements = {
             {.kind = StatementKind::declare_local, .operands = {2, 0, invalid_node, invalid_node}},
             {.kind = StatementKind::buffer_write, .operands = {0, 4, invalid_node, invalid_node}, .index = 1},
             {.kind = StatementKind::assign_local, .operands = {2, 1, invalid_node, invalid_node}},
             {.kind = StatementKind::buffer_write, .operands = {1, 4, invalid_node, invalid_node}, .index = 1}}}};
    const auto source = require(codegen::generate_msl(function), "generate shared expression MSL");
    const auto first = source.find(" = arg0[v2]");
    const auto assignment = source.find("v2 = 1u;", first);
    const auto second = source.find(" = arg0[v2]", assignment);
    check(first != std::string::npos && assignment != std::string::npos && second != std::string::npos,
          "MSL reevaluates a shared read after its index changes");
    check(first != std::string::npos && source.find(" = arg0[v2]", first + 1) == second &&
              second != std::string::npos && source.find(" = arg0[v2]", second + 1) == std::string::npos,
          "MSL emits a shared DAG read once per expression evaluation");
}
#endif

void stable_hashing() {
    Kernel1D first = [](BufferRead<float> input, BufferWrite<float> output) {
        output.write(dispatch_id().x, input.read(dispatch_id().x) + 1.0f);
    };
    Kernel1D same_on_another_line = [](BufferRead<float> input,
                                       BufferWrite<float> output) {
        output.write(dispatch_id().x, input.read(dispatch_id().x) + 1.0f);
    };
    Kernel1D different_constant = [](BufferRead<float> input,
                                     BufferWrite<float> output) {
        output.write(dispatch_id().x, input.read(dispatch_id().x) + 2.0f);
    };
    check(ir::stable_hash(runes::tests::executable(first)) ==
              ir::stable_hash(runes::tests::executable(same_on_another_line)),
          "source locations do not perturb the stable pipeline hash");
    check(ir::stable_hash(runes::tests::executable(first)) !=
              ir::stable_hash(runes::tests::executable(different_constant)),
          "constant bit patterns participate in the stable pipeline hash");
}

void full_control_flow() {
    Kernel1D kernel = [](BufferWrite<std::uint32_t> output) {
        set_block_size(1);
        Var<std::uint32_t> value = 0u;
        while_([&] { return value.load() < 10u; }, [&] {
            value.store(value.load() + (1u));
            if_(value.load() == 2u, [&] { continue_(); });
            if_(value.load() == 5u, [&] { break_(); });
        });
        if_else(value.load() < 5u,
                [&] { output.write(def(0u), 1u); },
                [&] {
                    if_else(value.load() == 5u,
                            [&] { output.write(def(0u), 2u); },
                            [&] { output.write(def(0u), 3u); });
                });
    };
    auto device = interpreter::create_device();
    auto output = device.create_buffer<std::uint32_t>(1u);
    auto pipeline = require(device.compile(kernel), "compile full control flow");
    run_1d(device, pipeline, 1u, output);
    check(require(output.download(), "download full control flow")[0] == 2u,
          "$while/$continue/$break/$elif/$else semantics");
}

void standard_builder_control_flow() {
    Kernel1D kernel = [](BufferWrite<std::uint32_t> output) {
        set_block_size(1);
        Var<std::uint32_t> value = 0u;
        for_(1u, 5u, [&](auto i) {
            if_else(i < 3u,
                    [&] { value.store(value.load() + (i)); },
                    [&] { value.store(value.load() + (1u)); });
        });
        while_([&] { return value.load() < 7u; }, [&] { value.store(value.load() + (1u)); });
        loop_([&] {
            value.store(value.load() + (1u));
            if_(value.load() == 9u, [&] { break_(); });
        });
        output.write(def(0u), value.load());
    };

    auto device = interpreter::create_device();
    auto output = device.create_buffer<std::uint32_t>(1u);
    auto pipeline = require(device.compile(kernel), "compile standard builders");
    run_1d(device, pipeline, 1u, output);
    check(require(output.download(), "download standard builders")[0] == 9u,
          "portable if/for/while/loop builder semantics");
}

void vector_add_and_uniform() {
    Kernel1D add = [](BufferRead<float> a, BufferRead<float> b,
                      Uniform<float> scale, BufferWrite<float> output) {
        set_block_size(4);
        const auto i = dispatch_id().x;
        if_(i < output.size(), [&] {
            output.write(i, (a.read(i) + b.read(i)) * scale.value());
        });
    };

    auto device = interpreter::create_device();
    const std::array<float, 4> a_values{1.0f, 2.0f, 3.0f, 4.0f};
    const std::array<float, 4> b_values{10.0f, 20.0f, 30.0f, 40.0f};
    auto a = require(device.create_buffer<float>(std::span{a_values}), "create a");
    auto b = require(device.create_buffer<float>(std::span{b_values}), "create b");
    auto scale = device.create_uniform(0.5f);
    auto output = device.create_buffer<float>(a_values.size());
    auto pipeline = require(device.compile(add), "compile add");
    run_1d(device, pipeline, 4u, a, b, scale, output);
    const auto result = require(output.download(), "download add");
    check(result == std::vector<float>({5.5f, 11.0f, 16.5f, 22.0f}),
          "interpreter vector add with uniform");
}

void private_array() {
    Kernel1D kernel = [](BufferRead<std::uint32_t> input,
                         BufferWrite<std::uint32_t> output) {
        set_block_size(2);
        Array<std::uint32_t, 2> local;
        const auto i = dispatch_id().x;
        local.write(def(0u), input.read(i));
        local.write(def(1u), input.read(i) + 7u);
        output.write(i, local.read(def(0u)) + local.read(def(1u)));
    };
    auto device = interpreter::create_device();
    const std::array<std::uint32_t, 3> values{1u, 2u, 3u};
    auto input = require(device.create_buffer<std::uint32_t>(std::span{values}), "create input");
    auto output = device.create_buffer<std::uint32_t>(values.size());
    auto pipeline = require(device.compile(kernel), "compile private array");
    run_1d(device, pipeline, 3u, input, output);
    check(require(output.download(), "download private array") ==
              std::vector<std::uint32_t>({9u, 11u, 13u}),
          "private fixed array semantics");
}

void shared_reduction() {
    Kernel1D reduce = [](BufferRead<std::uint32_t> input,
                         BufferWrite<std::uint32_t> output) {
        set_block_size(4);
        ThreadgroupArray<std::uint32_t, 4> tile;
        const auto local = thread_id().x;
        tile.write(local, input.read(dispatch_id().x));
        threadgroup_barrier();
        if_(local == 0u, [&] {
            Var<std::uint32_t> sum = 0u;
            for_(4u, [&](auto i) { sum.store(sum.load() + tile.read(i)); });
            output.write(threadgroup_id().x, sum.load());
        });
    };
    auto device = interpreter::create_device();
    const std::array<std::uint32_t, 8> values{1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u};
    auto input = require(device.create_buffer<std::uint32_t>(std::span{values}), "create reduction input");
    auto output = device.create_buffer<std::uint32_t>(2u);
    auto pipeline = require(device.compile(reduce), "compile reduction");
    run_1d(device, pipeline, 8u, input, output);
    check(require(output.download(), "download reduction") ==
              std::vector<std::uint32_t>({10u, 26u}),
          "threadgroup barrier and shared memory");
}

void atomic_histogram() {
    Kernel1D histogram = [](BufferRead<std::uint32_t> input,
                            BufferReadWrite<std::uint32_t> bins) {
        set_block_size(4);
        const auto i = dispatch_id().x;
        (void)bins.atomic_fetch_add(input.read(i), 1u);
    };
    auto device = interpreter::create_device();
    const std::array<std::uint32_t, 8> values{0u, 1u, 1u, 3u, 0u, 2u, 3u, 1u};
    auto input = require(device.create_buffer<std::uint32_t>(std::span{values}), "create histogram input");
    auto bins = device.create_buffer<std::uint32_t>(4u);
    auto pipeline = require(device.compile(histogram), "compile histogram");
    run_1d(device, pipeline, 8u, input, bins);
    check(require(bins.download(), "download histogram") ==
              std::vector<std::uint32_t>({2u, 3u, 1u, 2u}),
          "deterministic atomic histogram");
}

void texture_copy_and_sample() {
    Kernel2D copy = [](TextureRead<float4> source, TextureWrite<float4> target) {
        set_block_size(2, 2);
        const auto id = dispatch_id();
        const auto coordinate = dsl::make_uint2(id.x, id.y);
        target.write(coordinate, source.read(coordinate));
    };
    auto device = interpreter::create_device();
    const std::array<float4, 4> pixels{
        float4{1.0f, 0.0f, 0.0f, 1.0f}, float4{0.0f, 1.0f, 0.0f, 1.0f},
        float4{0.0f, 0.0f, 1.0f, 1.0f}, float4{1.0f, 1.0f, 1.0f, 1.0f}};
    auto source = device.create_texture2d<float4>(2u, 2u);
    auto target = device.create_texture2d<float4>(2u, 2u);
    require(source.upload(std::span{pixels}), "upload texture");
    auto pipeline = require(device.compile(copy), "compile texture copy");
    CommandEncoder encoder;
    require(encoder.dispatch(pipeline(source, target), DispatchSize::two(2u, 2u)), "record texture copy");
    auto submission = require(device.submit(std::move(encoder)), "submit texture copy");
    require(submission.wait(), "wait texture copy");
    check(require(target.download(), "download texture") ==
              std::vector<float4>(pixels.begin(), pixels.end()),
          "2D texture read/write");

    Kernel1D sample = [](TextureRead<float4> image, SamplerRef sampler,
                         BufferWrite<float4> output) {
        set_block_size(1);
        output.write(def(0u), image.sample_level(
            sampler, dsl::make_float2(0.25f, 0.25f), 0.0f));
    };
    auto nearest = device.create_sampler();
    auto sampled = device.create_buffer<float4>(1u);
    auto sample_pipeline = require(device.compile(sample), "compile texture sample");
    run_1d(device, sample_pipeline, 1u, source, nearest, sampled);
    const auto sampled_pixels = require(sampled.download(), "download sample");
    check(sampled_pixels[0].data == pixels[0].data, "explicit LOD texture sampling");
}

void texture_convolution() {
    Kernel2D blur = [](TextureRead<float4> source, TextureWrite<float4> target) {
        set_block_size(2, 2);
        const auto id = dispatch_id();
        const auto extent = source.size();
        Var<runes::float4> sum = float4{0.0f, 0.0f, 0.0f, 0.0f};
        for (std::int32_t dy = -1; dy <= 1; ++dy) {
            for (std::int32_t dx = -1; dx <= 1; ++dx) {
                Var<std::int32_t> x = cast<std::int32_t>(id.x) + dx;
                Var<std::int32_t> y = cast<std::int32_t>(id.y) + dy;
                if_(x.load() < 0, [&] { x.store(0); });
                if_(y.load() < 0, [&] { y.store(0); });
                if_(x.load() >= cast<std::int32_t>(extent.x), [&] {
                    x.store(cast<std::int32_t>(extent.x) - 1);
                });
                if_(y.load() >= cast<std::int32_t>(extent.y), [&] {
                    y.store(cast<std::int32_t>(extent.y) - 1);
                });
                sum.store(sum.load() + (source.read(dsl::make_uint2(cast<std::uint32_t>(x.load()),
                                                   cast<std::uint32_t>(y.load())))));
            }
        }
        target.write(dsl::make_uint2(id.x, id.y),
                     sum.load() /
                         float4{9.0f, 9.0f, 9.0f, 9.0f});
    };
    auto device = interpreter::create_device();
    std::array<float4, 9> pixels{};
    pixels[4] = float4{1.0f, 1.0f, 1.0f, 1.0f};
    auto source = device.create_texture2d<float4>(3u, 3u);
    auto target = device.create_texture2d<float4>(3u, 3u);
    require(source.upload(std::span{pixels}), "upload convolution source");
    auto pipeline = require(device.compile(blur), "compile convolution");
    CommandEncoder encoder;
    require(encoder.dispatch(pipeline(source, target), DispatchSize::two(3u, 3u)),
            "record convolution");
    auto submission = require(device.submit(std::move(encoder)), "submit convolution");
    require(submission.wait(), "wait convolution");
    const auto result = require(target.download(), "download convolution");
    for (const auto &pixel : result) {
        check(std::abs(pixel[0] - 1.0f / 9.0f) < 1e-6f,
              "interpreter texture convolution");
    }
}

void matrix_multiply() {
    Kernel1D multiply = [](BufferRead<float2x2> lhs,
                           BufferRead<float2x2> rhs,
                           BufferWrite<float2x2> output) {
        set_block_size(1);
        output.write(def(0u), lhs.read(def(0u)) * rhs.read(def(0u)));
    };
    float2x2 a{};
    a.columns[0] = float2{1.0f, 2.0f};
    a.columns[1] = float2{3.0f, 4.0f};
    float2x2 b{};
    b.columns[0] = float2{5.0f, 6.0f};
    b.columns[1] = float2{7.0f, 8.0f};
    auto device = interpreter::create_device();
    const std::array<float2x2, 1> av{a};
    const std::array<float2x2, 1> bv{b};
    auto ab = require(device.create_buffer<float2x2>(std::span{av}), "create matrix a");
    auto bb = require(device.create_buffer<float2x2>(std::span{bv}), "create matrix b");
    auto output = device.create_buffer<float2x2>(1u);
    auto pipeline = require(device.compile(multiply), "compile matrix multiply");
    run_1d(device, pipeline, 1u, ab, bb, output);
    const auto result = require(output.download(), "download matrix")[0];
    check(std::abs(result.columns[0][0] - 23.0f) < 1e-6f &&
              std::abs(result.columns[0][1] - 34.0f) < 1e-6f &&
              std::abs(result.columns[1][0] - 31.0f) < 1e-6f &&
              std::abs(result.columns[1][1] - 46.0f) < 1e-6f,
          "float matrix multiplication");
}

void matrix_transpose() {
    Kernel2D transpose = [](BufferRead<float> input, Uniform<std::uint32_t> width,
                            Uniform<std::uint32_t> height,
                            BufferWrite<float> output) {
        set_block_size(2, 2);
        const auto id = dispatch_id();
        if_((id.x < width.value()) & (id.y < height.value()), [&] {
            output.write(id.x * height.value() + id.y,
                         input.read(id.y * width.value() + id.x));
        });
    };

    auto device = interpreter::create_device();
    const std::array<float, 6> values{1.0f, 2.0f, 3.0f,
                                      4.0f, 5.0f, 6.0f};
    auto input = require(device.create_buffer<float>(std::span{values}),
                         "create transpose input");
    auto output = device.create_buffer<float>(values.size());
    auto width = device.create_uniform(3u);
    auto height = device.create_uniform(2u);
    auto pipeline = require(device.compile(transpose), "compile transpose");
    CommandEncoder encoder;
    require(encoder.dispatch(pipeline(input, width, height, output),
                             DispatchSize::two(3u, 2u)),
            "record transpose");
    auto submission = require(device.submit(std::move(encoder)), "submit transpose");
    require(submission.wait(), "wait transpose");
    check(require(output.download(), "download transpose") ==
              std::vector<float>({1.0f, 4.0f, 2.0f, 5.0f, 3.0f, 6.0f}),
          "2D matrix transpose");
}

void copy_and_dependencies() {
    Kernel1D increment = [](BufferRead<std::uint32_t> input,
                            BufferWrite<std::uint32_t> output) {
        set_block_size(4);
        output.write(dispatch_id().x, input.read(dispatch_id().x) + 1u);
    };
    auto device = interpreter::create_device();
    const std::array<std::uint32_t, 4> values{4u, 5u, 6u, 7u};
    auto source = require(device.create_buffer<std::uint32_t>(std::span{values}),
                          "create copy source");
    auto intermediate = device.create_buffer<std::uint32_t>(4u);
    auto output = device.create_buffer<std::uint32_t>(4u);
    auto pipeline = require(device.compile(increment), "compile after copy");
    CommandEncoder encoder;
    require(encoder.copy(source, intermediate, 4u), "record buffer copy");
    require(encoder.dispatch(pipeline(intermediate, output), 4u),
            "record dependent dispatch");
    check(encoder.dependency_count() == 1u,
          "resource dependency tracked between copy and dispatch");
    auto submission = require(device.submit(std::move(encoder)), "submit copy chain");
    require(submission.wait(), "wait copy chain");
    check(require(output.download(), "download copy chain") ==
              std::vector<std::uint32_t>({5u, 6u, 7u, 8u}),
          "copy executes before dependent dispatch");

    CommandEncoder invalid;
    auto overlap = invalid.copy(source, source, 3u, 0u, 1u);
    check(!overlap && overlap.error().code == ErrorCode::invalid_control_flow,
          "overlapping GPU copy rejected before backend submission");
}

void dimensions_casts_and_structs() {
    using Pair = Struct<float, float>;
    Callable<Pair(Value<float>)> duplicate = [](Value<float> value) {
        return make_struct(value, value + 1.0f);
    };
    Kernel3D kernel = [duplicate](BufferWrite<float> output) {
        set_block_size(2, 1, 1);
        const auto id = dispatch_id();
        const auto extent = dispatch_size();
        const auto linear = id.x + extent.x * (id.y + extent.y * id.z);
        const auto pair = duplicate(cast<float>(linear));
        output.write(linear, pair.get<0u>() + pair.get<1u>());
    };
    auto device = interpreter::create_device();
    auto output = device.create_buffer<float>(8u);
    auto pipeline = require(device.compile(kernel), "compile 3D/struct kernel");
    CommandEncoder encoder;
    require(encoder.dispatch(pipeline(output), DispatchSize::three(2u, 2u, 2u)),
            "record 3D dispatch");
    auto submission = require(device.submit(std::move(encoder)), "submit 3D dispatch");
    require(submission.wait(), "wait 3D dispatch");
    const auto result = require(output.download(), "download 3D dispatch");
    for (std::size_t i = 0; i < result.size(); ++i) {
        check(std::abs(result[i] - (2.0f * static_cast<float>(i) + 1.0f)) < 1e-6f,
              "3D IDs, cast, callable, and lowered struct");
    }
}

void diagnostics() {
    Kernel1D out_of_bounds = [](BufferWrite<float> output) {
        output.write(dispatch_id().x + 1u, 1.0f);
    };
    auto device = interpreter::create_device();
    auto output = device.create_buffer<float>(1u);
    auto pipeline = require(device.compile(out_of_bounds), "compile oob");
    CommandEncoder encoder;
    require(encoder.dispatch(pipeline(output), 1u), "record oob");
    auto submission = require(device.submit(std::move(encoder)), "submit oob");
    auto result = submission.wait();
    check(!result && result.error().code == ErrorCode::out_of_bounds &&
              !result.error().location.file.empty(),
          "out-of-bounds reports a source location");

    Kernel1D divergent = [](BufferWrite<std::uint32_t> output) {
        if_(thread_id().x == 0u, [&] { threadgroup_barrier(); });
        output.write(dispatch_id().x, 1u);
    };
    check(divergent.build_error().has_value() &&
              divergent.build_error()->code == ErrorCode::divergent_barrier,
          "nested barrier rejected before execution");

    Kernel1D stray_break = [](BufferWrite<std::uint32_t>) { break_(); };
    check(stray_break.build_error().has_value() &&
              stray_break.build_error()->code == ErrorCode::invalid_control_flow &&
              !stray_break.build_error()->location.file.empty(),
          "break outside a device loop reports its source location");

    Kernel1D zero_step = [](BufferWrite<std::uint32_t>) {
        for_(0u, 4u, 0u, [](auto) {});
    };
    check(zero_step.build_error().has_value() &&
              zero_step.build_error()->code == ErrorCode::invalid_control_flow,
          "zero for-loop step is rejected before code generation");

    Kernel1D return_before_barrier = [](BufferWrite<std::uint32_t> values) {
        if_(thread_id().x == 0u, [&] { return_(); });
        threadgroup_barrier();
        values.write(dispatch_id().x, 1u);
    };
    check(return_before_barrier.build_error().has_value() &&
              return_before_barrier.build_error()->code ==
                  ErrorCode::divergent_barrier,
          "early return in a barrier kernel is rejected before execution");

    Kernel1D one_dimensional = [](BufferWrite<std::uint32_t> values) {
        values.write(dispatch_id().x, 1u);
    };
    auto one_dimensional_pipeline = require(
        device.compile(one_dimensional), "compile dimensionality diagnostic");
    auto dimensional_output = device.create_buffer<std::uint32_t>(1u);
    CommandEncoder wrong_dimensions;
    auto dimensionality = wrong_dimensions.dispatch(
        one_dimensional_pipeline(dimensional_output), DispatchSize::two(1u, 2u));
    check(!dimensionality && dimensionality.error().code == ErrorCode::invalid_binding,
          "1D kernel rejects a 2D dispatch before backend submission");

    Kernel1D sample_empty = [](TextureRead<float4> image, SamplerRef sampler,
                               BufferWrite<float4> values) {
        values.write(def(0u), image.sample_level(
            sampler, dsl::make_float2(0.0f, 0.0f), 0.0f));
    };
    auto empty_texture = device.create_texture2d<float4>(0u, 0u);
    auto sampler = device.create_sampler();
    auto sample_output = device.create_buffer<float4>(1u);
    auto sample_pipeline = require(device.compile(sample_empty),
                                   "compile empty-texture diagnostic");
    CommandEncoder empty_texture_encoder;
    auto empty_extent = empty_texture_encoder.dispatch(
        sample_pipeline(empty_texture, sampler, sample_output), 1u);
    check(!empty_extent && empty_extent.error().code == ErrorCode::invalid_binding,
          "zero-sized textures are rejected before backend submission");

    CommandEncoder empty_encoder;
    auto empty_submission = device.submit(std::move(empty_encoder));
    check(!empty_submission &&
              empty_submission.error().code == ErrorCode::invalid_control_flow,
          "empty command submission is rejected");

    auto hidden_buffer = device.create_buffer<std::uint32_t>(1u);
    Kernel1D hidden_reference = [&hidden_buffer](BufferWrite<std::uint32_t>) { (void)hidden_buffer.download_at(0u); };
    check(hidden_reference.build_error().has_value() &&
              hidden_reference.build_error()->code == ErrorCode::invalid_binding &&
              !hidden_reference.build_error()->location.file.empty(),
          "host resource content reads are rejected during recording");

    Kernel1D unsupported_lod = [](TextureRead<float4> image, SamplerRef sampler,
                                  BufferWrite<float4> values) {
        values.write(def(0u), image.sample_level(
            sampler, dsl::make_float2(0.5f, 0.5f), 1.0f));
    };
    check(unsupported_lod.build_error().has_value() &&
              unsupported_lod.build_error()->code == ErrorCode::unsupported,
          "nonzero texture LOD is rejected consistently before either backend");

#ifndef NDEBUG
    Kernel1D divide_by_zero = [](BufferRead<std::uint32_t> input,
                                 BufferWrite<std::uint32_t> values) {
        values.write(def(0u), input.read(def(0u)) / 0u);
    };
    const std::array<std::uint32_t, 1> numerator{7u};
    auto division_input = require(
        device.create_buffer<std::uint32_t>(std::span{numerator}),
        "create division diagnostic input");
    auto division_output = device.create_buffer<std::uint32_t>(1u);
    auto division_pipeline = require(device.compile(divide_by_zero),
                                     "compile division diagnostic");
    CommandEncoder division_encoder;
    require(division_encoder.dispatch(
                division_pipeline(division_input, division_output), 1u),
            "record division diagnostic");
    auto division_submission = require(device.submit(std::move(division_encoder)),
                                       "submit division diagnostic");
    auto division_result = division_submission.wait();
    check(!division_result &&
              division_result.error().code == ErrorCode::execution_failed &&
              !division_result.error().location.file.empty() &&
              division_result.error().node_id !=
                  std::numeric_limits<std::uint32_t>::max(),
          "arithmetic execution error carries source location and IR node ID");
#endif
}

} // namespace

int main() {
    expression_and_control_flow();
#ifdef RUNES_TEST_MSL
    msl_expression_evaluation_scope();
#endif
    stable_hashing();
    full_control_flow();
    standard_builder_control_flow();
    vector_add_and_uniform();
    private_array();
    shared_reduction();
    atomic_histogram();
    texture_copy_and_sample();
    texture_convolution();
    matrix_multiply();
    matrix_transpose();
    copy_and_dependencies();
    dimensions_casts_and_structs();
    diagnostics();
    if (failures == 0) { std::cout << "All Runes core tests passed.\n"; }
    return failures == 0 ? 0 : 1;
}
