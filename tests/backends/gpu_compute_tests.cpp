#include "../common/backend_device.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <span>
#include <vector>

using namespace runes;

namespace {

template<typename T>
T require(std::expected<T, Error> result, const char *operation) {
    if (!result) {
        std::cerr << operation << ": " << result.error().describe() << '\n';
        std::exit(1);
    }
    return std::move(*result);
}

void require(std::expected<void, Error> result, const char *operation) {
    if (!result) {
        std::cerr << operation << ": " << result.error().describe() << '\n';
        std::exit(1);
    }
}

template<typename Pipeline, typename... Resources>
void run_1d(Device &device, Pipeline &pipeline, std::uint32_t count,
            std::uint32_t group, Resources &...resources) {
    CommandEncoder encoder;
    require(encoder.dispatch(pipeline(resources...), count, group), "record dispatch");
    auto submission = require(device.submit(std::move(encoder)), "submit");
    require(submission.wait(), "wait");
}

} // namespace

int main(int argc, char **argv) {
    auto maybe_device = tests::create_device(argc > 1 ? argv[1] : "--metal");
    if (!maybe_device) {
        std::cerr << "GPU unavailable: " << maybe_device.error().describe() << '\n';
        return maybe_device.error().code == ErrorCode::backend_unavailable ? 77 : 1;
    }
    auto device = std::move(*maybe_device);

    // One resource needs 32 bytes of RunesParams, not its 20 bytes of field payload.
    // Explicitly read both metadata fields so GPU API Validation checks the binding size.
    Kernel2D metadata = [](BufferWrite<std::uint32_t> result) {
        const auto id = dispatch_id();
        const auto size = dispatch_size();
        result.write(id.y * size.x + id.x, size.x + size.y + result.size());
    };
    auto metadata_output = device.create_buffer<std::uint32_t>(35u);
    auto metadata_pipeline = require(device.compile(metadata), "compile metadata padding regression");
    CommandEncoder metadata_encoder;
    require(metadata_encoder.dispatch(metadata_pipeline(metadata_output),
                DispatchSize::two(7u, 5u), ThreadgroupSize::two(4u, 4u)), "record metadata regression");
    require(require(device.submit(std::move(metadata_encoder)), "submit metadata regression").wait(),
            "wait metadata regression");
    if (require(metadata_output.download(), "download metadata regression") !=
        std::vector<std::uint32_t>(35u, 47u)) {
        std::cerr << "GPU metadata layout mismatch\n";
        return 1;
    }

    Kernel1D add = [](BufferRead<float> a, BufferRead<float> b,
                      Uniform<float> scale, BufferWrite<float> output) {
        const auto i = dispatch_id().x;
        if_(i < output.size(), [&] {
            output.write(i, (a.read(i) + b.read(i)) * scale.value());
        });
    };
    const std::array<float, 4> av{1.0f, 2.0f, 3.0f, 4.0f};
    const std::array<float, 4> bv{10.0f, 20.0f, 30.0f, 40.0f};
    auto a = require(device.create_buffer<float>(std::span{av}), "create a");
    auto b = require(device.create_buffer<float>(std::span{bv}), "create b");
    auto scale = device.create_uniform(0.5f);
    auto output = device.create_buffer<float>(4u);
    auto add_pipeline = require(device.compile(add), "compile add");
    auto fast_add_pipeline = require(
        device.compile(add, CompileOptions{.fast_math = true}),
        "compile fast-math add variant");
    if (device.implementation()->kind() == detail::BackendKind::metal &&
        fast_add_pipeline.generated_source() != add_pipeline.generated_source()) {
        std::cerr << "compile options unexpectedly changed structural MSL\n";
        return 1;
    }
    run_1d(device, add_pipeline, 4u, 4u, a, b, scale, output);
    if (require(output.download(), "download add") !=
        std::vector<float>({5.5f, 11.0f, 16.5f, 22.0f})) {
        std::cerr << "GPU vector add mismatch\n";
        return 1;
    }

    Kernel1D reduce = [](BufferRead<std::uint32_t> input,
                         BufferWrite<std::uint32_t> result) {
        ThreadgroupArray<std::uint32_t, 4> shared;
        shared.write(thread_id().x, input.read(dispatch_id().x));
        threadgroup_barrier();
        if_(thread_id().x == 0u, [&] {
            Var<std::uint32_t> sum = 0u;
            for_(4u, [&](auto i) { sum.store(sum.load() + shared.read(i)); });
            result.write(threadgroup_id().x, sum.load());
        });
    };
    const std::array<std::uint32_t, 8> rv{1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u};
    auto reduction_input = require(
        device.create_buffer<std::uint32_t>(std::span{rv}), "create reduction input");
    auto reduction_output = device.create_buffer<std::uint32_t>(2u);
    auto reduction_pipeline = require(device.compile(reduce), "compile reduction");
    run_1d(device, reduction_pipeline, 8u, 4u, reduction_input, reduction_output);
    if (require(reduction_output.download(), "download reduction") !=
        std::vector<std::uint32_t>({10u, 26u})) {
        std::cerr << "GPU reduction mismatch\n";
        return 1;
    }

    Kernel1D histogram = [](BufferRead<std::uint32_t> input,
                            BufferReadWrite<std::uint32_t> bins) {
        (void)bins.atomic_fetch_add(input.read(dispatch_id().x), 1u);
    };
    const std::array<std::uint32_t, 8> hv{0u, 1u, 1u, 3u, 0u, 2u, 3u, 1u};
    auto histogram_input = require(
        device.create_buffer<std::uint32_t>(std::span{hv}), "create histogram input");
    auto bins = device.create_buffer<std::uint32_t>(4u);
    auto histogram_pipeline = require(device.compile(histogram), "compile histogram");
    run_1d(device, histogram_pipeline, 8u, 4u, histogram_input, bins);
    if (require(bins.download(), "download histogram") !=
        std::vector<std::uint32_t>({2u, 3u, 1u, 2u})) {
        std::cerr << "GPU histogram mismatch\n";
        return 1;
    }

    Kernel2D transpose = [](BufferRead<float> input, Uniform<std::uint32_t> width,
                            Uniform<std::uint32_t> height,
                            BufferWrite<float> result) {
        const auto id = dispatch_id();
        if_((id.x < width.value()) & (id.y < height.value()), [&] {
            result.write(id.x * height.value() + id.y,
                         input.read(id.y * width.value() + id.x));
        });
    };
    const std::array<float, 6> matrix{1.0f, 2.0f, 3.0f,
                                      4.0f, 5.0f, 6.0f};
    auto matrix_input = require(device.create_buffer<float>(std::span{matrix}),
                                "create transpose input");
    auto matrix_output = device.create_buffer<float>(matrix.size());
    auto matrix_width = device.create_uniform(3u);
    auto matrix_height = device.create_uniform(2u);
    auto transpose_pipeline = require(device.compile(transpose), "compile transpose");
    CommandEncoder transpose_encoder;
    require(transpose_encoder.dispatch(
                transpose_pipeline(matrix_input, matrix_width, matrix_height,
                                   matrix_output),
                DispatchSize::two(3u, 2u), ThreadgroupSize::two(2u, 2u)),
            "record GPU transpose");
    auto transpose_submission = require(device.submit(std::move(transpose_encoder)),
                                        "submit GPU transpose");
    require(transpose_submission.wait(), "wait GPU transpose");
    if (require(matrix_output.download(), "download GPU transpose") !=
        std::vector<float>({1.0f, 4.0f, 2.0f, 5.0f, 3.0f, 6.0f})) {
        std::cerr << "GPU matrix transpose mismatch\n";
        return 1;
    }

    Kernel2D copy = [](TextureRead<float4> source, TextureWrite<float4> target) {
        const auto id = dispatch_id();
        const auto coordinate = dsl::make_uint2(id.x, id.y);
        target.write(coordinate, source.read(coordinate));
    };
    const std::array<float4, 4> pixels{
        float4{1.0f, 0.0f, 0.0f, 1.0f}, float4{0.0f, 1.0f, 0.0f, 1.0f},
        float4{0.0f, 0.0f, 1.0f, 1.0f}, float4{1.0f, 1.0f, 1.0f, 1.0f}};
    auto source = device.create_texture2d<float4>(2u, 2u);
    auto target = device.create_texture2d<float4>(2u, 2u);
    require(source.upload(std::span{pixels}), "upload texture");
    auto texture_pipeline = require(device.compile(copy), "compile texture copy");
    CommandEncoder encoder;
    require(encoder.dispatch(texture_pipeline(source, target),
                             DispatchSize::two(2u, 2u),
                             ThreadgroupSize::two(2u, 2u)), "record texture copy");
    auto submission = require(device.submit(std::move(encoder)), "submit texture copy");
    require(submission.wait(), "wait texture copy");
    if (require(target.download(), "download texture") !=
        std::vector<float4>(pixels.begin(), pixels.end())) {
        std::cerr << "GPU texture mismatch\n";
        return 1;
    }

    Kernel1D sample = [](TextureRead<float4> image, SamplerRef texture_sampler,
                         BufferWrite<float4> result) {
        result.write(def(0u), image.sample_level(
            texture_sampler, dsl::make_float2(0.25f, 0.25f), 0.0f));
    };
    auto texture_sampler = device.create_sampler();
    auto sample_output = device.create_buffer<float4>(1u);
    auto sample_pipeline = require(device.compile(sample), "compile GPU sampling");
    run_1d(device, sample_pipeline, 1u, 1u,
           source, texture_sampler, sample_output);
    if (require(sample_output.download(), "download GPU sample")[0] != pixels[0]) {
        std::cerr << "GPU explicit-LOD sampling mismatch\n";
        return 1;
    }

    Kernel2D blur = [](TextureRead<float4> input, TextureWrite<float4> result) {
        const auto id = dispatch_id();
        const auto extent = input.size();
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
                sum.store(sum.load() + (input.read(dsl::make_uint2(cast<std::uint32_t>(x.load()),
                                                  cast<std::uint32_t>(y.load())))));
            }
        }
        result.write(dsl::make_uint2(id.x, id.y),
                     sum.load() /
                         float4{9.0f, 9.0f, 9.0f, 9.0f});
    };
    std::array<float4, 9> blur_pixels{};
    blur_pixels[4] = float4{1.0f, 1.0f, 1.0f, 1.0f};
    auto blur_source = device.create_texture2d<float4>(3u, 3u);
    auto blur_target = device.create_texture2d<float4>(3u, 3u);
    require(blur_source.upload(std::span{blur_pixels}), "upload GPU blur source");
    auto blur_pipeline = require(device.compile(blur), "compile GPU convolution");
    CommandEncoder blur_encoder;
    require(blur_encoder.dispatch(blur_pipeline(blur_source, blur_target),
                                  DispatchSize::two(3u, 3u),
                                  ThreadgroupSize::two(2u, 2u)),
            "record GPU convolution");
    auto blur_submission = require(device.submit(std::move(blur_encoder)),
                                   "submit GPU convolution");
    require(blur_submission.wait(), "wait GPU convolution");
    for (const auto &pixel : require(blur_target.download(), "download GPU blur")) {
        if (std::abs(pixel[0] - 1.0f / 9.0f) > 1e-5f) {
            std::cerr << "GPU convolution mismatch\n";
            return 1;
        }
    }

    const std::array<std::uint32_t, 3> copy_values{9u, 8u, 7u};
    auto copy_source = require(
        device.create_buffer<std::uint32_t>(std::span{copy_values}), "create copy source");
    auto copy_target = device.create_buffer<std::uint32_t>(3u);
    CommandEncoder copy_encoder;
    require(copy_encoder.copy(copy_source, copy_target, 3u), "record GPU copy");
    auto copy_submission = require(device.submit(std::move(copy_encoder)), "submit GPU copy");
    require(copy_submission.wait(), "wait GPU copy");
    if (require(copy_target.download(), "download GPU copy") !=
        std::vector<std::uint32_t>(copy_values.begin(), copy_values.end())) {
        std::cerr << "GPU buffer copy mismatch\n";
        return 1;
    }

    std::cout << "All Runes GPU tests passed on " << device.name() << ".\n";
    return 0;
}
