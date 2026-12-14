#include "../common/recording.hpp"
#ifdef RUNES_TEST_MSL_GRAPHICS
#include <runes/codegen/msl_graphics.hpp>
#endif
#ifdef RUNES_TEST_MSL
#include <runes/codegen/msl.hpp>
#endif
#include "../common/backend_device.hpp"

#ifdef RUNES_TEST_METAL
#include <runes/backends/metal.hpp>
#endif
#ifdef RUNES_TEST_MSL_GRAPHICS
#include <runes/graphics.hpp>
#endif

#include <algorithm>
#include <array>
#include <iostream>
#include <limits>
#include <span>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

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
T require(std::expected<T, Error> result) {
    if (!result) { throw std::runtime_error{result.error().describe()}; }
    return std::move(*result);
}

void require(std::expected<void, Error> result) {
    if (!result) { throw std::runtime_error{result.error().describe()}; }
}

template<typename F>
void expect_length_error(F &&operation, const char *message) {
    try {
        operation();
        check(false, message);
    } catch (const std::length_error &) {
    }
}

void structural_hashing() {
    Kernel1D kernel = [](TextureRead<float4> image, BufferWrite<std::uint32_t> out) {
        out.write(def(0u), image.size().x);
    };
    auto width = runes::tests::executable(kernel);
    auto height = width;
    for (auto &node : height.nodes) {
        if (node.kind == ir::NodeKind::texture_size && node.immediate[0] == 0u) {
            node.immediate[0] = 1u;
        }
    }
    require(ir::validate(width));
    require(ir::validate(height));
#ifdef RUNES_TEST_MSL
    check(require(codegen::generate_msl(width)) != require(codegen::generate_msl(height)),
          "texture extent variants have different generated programs");
#endif
    check(ir::stable_hash(width) != ir::stable_hash(height),
          "texture extent axis participates in the pipeline hash");

    width.blocks.push_back(ir::Block{.id = 1u});
    auto different_entry = width;
    different_entry.entry_block = 1u;
    require(ir::validate(width));
    require(ir::validate(different_entry));
    check(ir::stable_hash(width) != ir::stable_hash(different_entry),
          "entry block participates in the pipeline hash");

    auto relocated = width;
    for (auto &node : relocated.nodes) {
        node.location = SourceLocation{.file = "another.cpp", .line = 99u};
    }
    for (auto &block : relocated.blocks) {
        for (auto &statement : block.statements) { statement.location = {}; }
    }
    check(ir::stable_hash(width) == ir::stable_hash(relocated),
          "diagnostic locations do not affect structural hashing");
}

void unreferenced_writes(const Device &device) {
    ir::Function function;
    function.blocks.push_back({.id = 0});
    // An unreferenced block may contain unchecked parameter indices. Leave
    // it in the compiled IR so pipeline access analysis sees the same input.
    function.blocks.push_back({.id = 1,
                               .statements = {{.kind = ir::StatementKind::buffer_write, .index = 0},
                                              {.kind = ir::StatementKind::texture_write, .index = 1}}});
    auto kernel = require(Kernel::create(std::move(function)));
    require(device.compile(kernel, {.optimize_ir = false}));
}

void resource_ranges(Device &device) {
    auto source = device.create_buffer<std::uint32_t>(4u);
    auto target = device.create_buffer<std::uint32_t>(4u);
    const auto maximum = std::numeric_limits<std::size_t>::max();
    for (const auto offsets : {std::pair{maximum, std::size_t{0}},
                               std::pair{std::size_t{0}, maximum}}) {
        CommandEncoder encoder;
        const auto result = encoder.copy(source, target, 2u, offsets.first, offsets.second);
        check(!result && result.error().code == ErrorCode::out_of_bounds && encoder.empty(),
              "overflowing copy offsets are rejected without recording a command");
    }
    CommandEncoder invalid_count;
    const auto count_result = invalid_count.copy(source, target, maximum, 1u, 1u);
    check(!count_result && count_result.error().code == ErrorCode::out_of_bounds,
          "overflowing copy count is rejected");

    require(source.upload_at(3u, 42u));
    CommandEncoder valid;
    require(valid.copy(source, target, 1u, 3u, 3u));
    require(require(device.submit(std::move(valid))).wait());
    check(require(target.download_at(3u)) == 42u, "copy ending at the buffer boundary succeeds");

    expect_length_error([&] {
        (void)device.create_buffer<float4>(maximum / sizeof(float4) + 1u);
    }, "overflowing buffer allocation is rejected before multiplying its size");
    constexpr auto side = std::uint32_t{1} << (sizeof(std::size_t) * 4u - 2u);
    expect_length_error([&] {
        (void)device.create_texture2d<float4>(side, side);
    }, "overflowing texture allocation is rejected before multiplying its extent");
}

template<std::size_t N>
void aggregate_components(Device &device) {
    Kernel1D kernel = [](BufferRead<FloatVec<N>> vectors,
                         BufferRead<FloatMatrix<N>> matrices,
                         Uniform<BoolVec<N>> flags, BufferWrite<float> output) {
        set_block_size(2);
        constexpr auto stride = static_cast<std::uint32_t>(N * N + 2u * N);
        const auto i = dispatch_id().x;
        const auto vector = vectors.read(i);
        const auto matrix = matrices.read(i);
        const auto mask = flags.value();
        [&]<std::size_t... Row>(std::index_sequence<Row...>) {
            (output.write(i * stride + static_cast<std::uint32_t>(Row),
                          dsl::extract<Row>(vector)), ...);
            (output.write(i * stride + static_cast<std::uint32_t>(N + N * N + Row),
                          cast<float>(dsl::extract<Row>(mask))), ...);
        }(std::make_index_sequence<N>{});
        // Flatten the matrix indices to avoid nested pack-capturing lambdas,
        // which crash MSVC 19.51 during code generation.
        [&]<std::size_t... Element>(std::index_sequence<Element...>) {
            (output.write(i * stride + static_cast<std::uint32_t>(N + Element),
                          dsl::extract<Element % N>(dsl::extract<Element / N>(matrix))), ...);
        }(std::make_index_sequence<N * N>{});
    };
    std::array<FloatVec<N>, 2> vectors{};
    std::array<FloatMatrix<N>, 2> matrices{};
    BoolVec<N> flags{};
    std::vector<float> expected;
    for (std::size_t row = 0; row < N; ++row) { flags[row] = row % 2u != 0u; }
    for (std::size_t i = 0; i < vectors.size(); ++i) {
        for (std::size_t row = 0; row < N; ++row) {
            vectors[i][row] = static_cast<float>(i * 100u + row + 1u);
            expected.push_back(vectors[i][row]);
        }
        for (std::size_t column = 0; column < N; ++column) {
            for (std::size_t row = 0; row < N; ++row) {
                matrices[i].columns[column][row] = static_cast<float>(i * 100u + column * 10u + row);
                expected.push_back(matrices[i].columns[column][row]);
            }
        }
        for (std::size_t row = 0; row < N; ++row) {
            expected.push_back(flags[row] ? 1.0f : 0.0f);
        }
    }
    auto vector_buffer = require(device.create_buffer<FloatVec<N>>(std::span{vectors}));
    auto matrix_buffer = require(device.create_buffer<FloatMatrix<N>>(std::span{matrices}));
    auto uniform = device.create_uniform(flags);
    auto output = device.create_buffer<float>(expected.size());
    auto pipeline = require(device.compile(kernel));
    CommandEncoder encoder;
    require(encoder.dispatch(pipeline(vector_buffer, matrix_buffer, uniform, output), 2u));
    require(require(device.submit(std::move(encoder))).wait());
    check(require(output.download()) == expected,
          "all vector, matrix and bool-uniform components retain their values and layout");
}

void dispatch_extent_overflow(Device &device) {
    Kernel1D kernel = [](BufferWrite<std::uint32_t> out) {
        set_block_size(std::numeric_limits<std::uint32_t>::max());
        out.write(dispatch_id().x, 7u);
    };
    auto output = device.create_buffer<std::uint32_t>(2u);
    auto pipeline = require(device.compile(kernel));
    CommandEncoder encoder;
    // Only two active lanes; a huge nominal group must not overflow or be iterated in full.
    require(encoder.dispatch(pipeline(output), 2u));
    require(require(device.submit(std::move(encoder))).wait());
    check(require(output.download()) == std::vector<std::uint32_t>({7u, 7u}),
          "large threadgroup extent still executes its active lanes");
}

void integer_casts(Device &device) {
    Kernel1D kernel = [](BufferRead<std::uint32_t> input,
                         BufferWrite<std::uint32_t> output) {
        set_block_size(4);
        const auto i = dispatch_id().x;
        output.write(i, cast<std::uint32_t>(cast<std::int32_t>(input.read(i))));
    };
    const std::array<std::uint32_t, 4> values{0u, 0x7fffffffu, 0x80000000u, 0xffffffffu};
    auto input = require(device.create_buffer<std::uint32_t>(std::span{values}));
    auto output = device.create_buffer<std::uint32_t>(values.size());
    auto pipeline = require(device.compile(kernel));
    CommandEncoder encoder;
    require(encoder.dispatch(pipeline(input, output), 4u));
    require(require(device.submit(std::move(encoder))).wait());
    check(require(output.download()) == std::vector<std::uint32_t>(values.begin(), values.end()),
          "signed/unsigned integer casts preserve all 32 bits");
}

#ifndef NDEBUG
void check_numeric_error(const std::expected<void, Error> &result, Device &device) {
    check(!result && result.error().code == ErrorCode::execution_failed,
          "Debug host execution diagnoses invalid numeric inputs");
    if (device.implementation()->kind() == rhi::BackendKind::interpreter) {
        check(!result && !result.error().location.file.empty() &&
                  result.error().node_id != ir::invalid_node,
              "Interpreter numeric diagnostics retain source location and node ID");
    }
}
#endif

void repeated_texture_sampling(Device &device, [[maybe_unused]] bool check_diagnostics) {
    Kernel1D kernel = [](TextureRead<float4> image, SamplerRef sampler,
                         BufferRead<float2> coordinates, BufferWrite<float4> output) {
        set_block_size(2);
        const auto i = dispatch_id().x;
        output.write(i, image.sample_level(sampler, coordinates.read(i), 0.0f));
    };
    const std::array pixels{float4{1.0f, 0.0f, 0.0f, 1.0f},
                            float4{0.0f, 1.0f, 0.0f, 1.0f},
                            float4{0.0f, 0.0f, 1.0f, 1.0f},
                            float4{1.0f, 1.0f, 1.0f, 1.0f}};
    const std::array coordinates{float2{0.0f, 0.25f}, float2{1.0f, 0.25f},
                                 float2{-1.0f, 0.25f}, float2{0.25f, 0.0f},
                                 float2{0.0f, 0.0f}, float2{-0.125f, 0.25f}};
    const std::vector expected{float4{0.5f, 0.5f, 0.0f, 1.0f},
                               float4{0.5f, 0.5f, 0.0f, 1.0f},
                               float4{0.5f, 0.5f, 0.0f, 1.0f},
                               float4{0.5f, 0.0f, 0.5f, 1.0f},
                               float4{0.5f, 0.5f, 0.5f, 1.0f},
                               float4{0.25f, 0.75f, 0.0f, 1.0f}};
    auto image = device.create_texture2d<float4>(2u, 2u);
    require(image.upload(std::span{pixels}));
    auto input = require(device.create_buffer<float2>(std::span{coordinates}));
    auto output = device.create_buffer<float4>(coordinates.size());
    auto sampler = device.create_sampler(SamplerDesc{
        .filter = TextureFilter::linear,
        .address_u = TextureAddressMode::repeat,
        .address_v = TextureAddressMode::repeat,
    });
    auto pipeline = require(device.compile(kernel));
    CommandEncoder encoder;
    require(encoder.dispatch(pipeline(image, sampler, input, output), 6u));
    require(require(device.submit(std::move(encoder))).wait());
    check(require(output.download()) == expected,
          "linear repeat sampling interpolates across both texture seams");

    sampler = device.create_sampler(SamplerDesc{.filter = TextureFilter::linear});
    CommandEncoder clamped;
    require(clamped.dispatch(pipeline(image, sampler, input, output), 6u));
    require(require(device.submit(std::move(clamped))).wait());
    check(require(output.download()) == std::vector<float4>{
              pixels[0], pixels[1], pixels[0], pixels[0], pixels[0], pixels[0]},
          "linear clamp sampling keeps edge texels outside the normalized extent");

#ifndef NDEBUG
    if (check_diagnostics) {
        for (const float value : {std::numeric_limits<float>::infinity(),
                                  -std::numeric_limits<float>::infinity(),
                                  std::numeric_limits<float>::quiet_NaN()}) {
            for (const auto coordinate : {float2{value, 0.5f}, float2{0.5f, value}}) {
                require(input.upload_at(0u, coordinate));
                CommandEncoder invalid;
                require(invalid.dispatch(pipeline(image, sampler, input, output), 1u));
                check_numeric_error(require(device.submit(std::move(invalid))).wait(), device);
            }
        }
    }
#endif
}

void arithmetic_domains(Device &device) {
    for (const bool remainder : {false, true}) {
        const Kernel1D kernel = [remainder](BufferRead<std::int32_t> input,
                                            BufferWrite<std::int32_t> output) {
            if (remainder) {
                output.write(def(0u), input.read(0u) % input.read(1u));
            } else {
                output.write(def(0u), input.read(0u) / input.read(1u));
            }
        };
        const std::array<std::int32_t, 2> values{-17, 4};
        auto input = require(device.create_buffer<std::int32_t>(std::span{values}));
        auto output = device.create_buffer<std::int32_t>(1u);
        auto pipeline = require(device.compile(kernel));
        CommandEncoder encoder;
        require(encoder.dispatch(pipeline(input, output), 1u));
        require(require(device.submit(std::move(encoder))).wait());
        check(require(output.download_at(0u)) == (remainder ? -1 : -4),
              "host integer division and remainder preserve signed truncation");
#ifndef NDEBUG
        for (const auto pair : {std::array<std::int32_t, 2>{1, 0},
                               std::array<std::int32_t, 2>{std::numeric_limits<std::int32_t>::min(), -1}}) {
            require(input.upload(std::span{pair}));
            CommandEncoder invalid;
            require(invalid.dispatch(pipeline(input, output), 1u));
            check_numeric_error(require(device.submit(std::move(invalid))).wait(), device);
        }
#endif
    }
    const Kernel1D convert = [](Uniform<float> value, BufferWrite<std::uint32_t> output) {
        output.write(def(0u), cast<std::uint32_t>(value.value()));
    };
    auto pipeline = require(device.compile(convert));
    auto output = device.create_buffer<std::uint32_t>(1u);
#ifndef NDEBUG
    for (const float value : {-1.0f, 4294967296.0f, std::numeric_limits<float>::infinity(),
                              std::numeric_limits<float>::quiet_NaN()}) {
        auto uniform = device.create_uniform(value);
        CommandEncoder encoder;
        require(encoder.dispatch(pipeline(uniform, output), 1u));
        check_numeric_error(require(device.submit(std::move(encoder))).wait(), device);
    }
#endif
    auto fraction = device.create_uniform(-0.5f);
    CommandEncoder valid;
    require(valid.dispatch(pipeline(fraction, output), 1u));
    require(require(device.submit(std::move(valid))).wait());
    check(require(output.download_at(0u)) == 0u, "float-to-integer conversions truncate before casting");

    const Kernel1D signed_convert = [](Uniform<float> value, BufferWrite<std::int32_t> output) {
        output.write(def(0u), cast<std::int32_t>(value.value()));
    };
    auto signed_pipeline = require(device.compile(signed_convert));
    auto signed_output = device.create_buffer<std::int32_t>(1u);
#ifndef NDEBUG
    for (const float value : {2147483648.0f, -2147483904.0f}) {
        auto uniform = device.create_uniform(value);
        CommandEncoder encoder;
        require(encoder.dispatch(signed_pipeline(uniform, signed_output), 1u));
        check_numeric_error(require(device.submit(std::move(encoder))).wait(), device);
    }
#endif
    auto minimum = device.create_uniform(-2147483648.0f);
    CommandEncoder signed_valid;
    require(signed_valid.dispatch(signed_pipeline(minimum, signed_output), 1u));
    require(require(device.submit(std::move(signed_valid))).wait());
    check(require(signed_output.download_at(0u)) == std::numeric_limits<std::int32_t>::min(),
          "the minimum signed integer remains a valid float-to-integer conversion");
}

#ifdef RUNES_TEST_MSL_GRAPHICS
void graphics_matrix_columns() {
    using namespace runes::graphics;
    using Outputs = StageIO<Position>;
    using Colors = StageIO<Color<0u, float4>>;
    using Resources = ResourceContract<Resource<"transform", Uniform<float4x4>>>;
    const auto vertex = make_vertex_shader<EmptyIO, Outputs, Resources>(
        [](VertexInput<EmptyIO>, VertexOutput<Outputs> out, auto resources) {
            out.position(dsl::extract<1u>(resources.template get<"transform">().value()));
        });
    const auto fragment = make_fragment_shader<EmptyIO, Colors>(
        [](FragmentInput<EmptyIO>, FragmentOutput<Colors> out) {
            out.color(float4{1.0f, 0.0f, 0.0f, 1.0f});
        });
    const auto source = require(runes::codegen::generate_graphics_msl(
        runes::tests::executable(vertex), runes::tests::executable(fragment), VertexLayout{sizeof(float4)}));
    check(source.find("[1]") != std::string::npos,
          "graphics MSL indexes matrix columns instead of using vector swizzles");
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
        auto device = std::move(*selected);
        const auto backend = device.implementation()->kind();
        const bool host = backend == rhi::BackendKind::interpreter || backend == rhi::BackendKind::cpu;
        structural_hashing();
        unreferenced_writes(device);
        resource_ranges(device);
        aggregate_components<2u>(device);
        aggregate_components<3u>(device);
        aggregate_components<4u>(device);
        integer_casts(device);
        repeated_texture_sampling(device, host);
        if (host) arithmetic_domains(device);
        if (backend == rhi::BackendKind::interpreter) {
            dispatch_extent_overflow(device);
        }
#ifdef RUNES_TEST_MSL_GRAPHICS
        graphics_matrix_columns();
#endif
        return failures == 0 ? 0 : 1;
    } catch (const std::exception &error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
