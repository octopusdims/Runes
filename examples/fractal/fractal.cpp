#include "fractal.hpp"
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>

namespace runes::examples::fractal {

namespace {
// All fractal arithmetic is recorded by Runes and compiled through its selected backend.
// Mutable temporaries are intentional: an Expr references variables, it is not a saved value.
auto fractal_kernel() {
    return Kernel2D{
        [](TextureWrite<float4> image, Uniform<float4> camera, Uniform<std::uint32_t> max_iterations) {
            const auto id = dispatch_id();
            const auto size = dispatch_size();
            const auto view = camera.value();
            Float cx = (cast<float>(id.x) + 0.5f - cast<float>(size.x) * 0.5f) * dsl::extract<2>(view) +
                       dsl::extract<0>(view);
            Float cy = (cast<float>(id.y) + 0.5f - cast<float>(size.y) * 0.5f) * dsl::extract<2>(view) +
                       dsl::extract<1>(view);
            Float x = 0.0f, y = 0.0f, xx = 0.0f, yy = 0.0f;
            runes::UInt count = 0u;
            while_(count < max_iterations.value() && xx + yy <= 4.0f, [&] {
                Float next_y = 2.0f * x * y + cy;
                x = xx - yy + cx;
                y = static_cast<dsl::Expr<float>>(next_y);
                xx = x * x;
                yy = y * y;
                count += 1u;
            });
            const auto pixel = dsl::make_uint2(id.x, id.y);
            if_else(
                count == max_iterations.value(),
                [&] { image.write(pixel, dsl::make_float4(0.005f, 0.008f, 0.018f, 1.0f)); },
                [&] {
                    Float t = cast<float>(count % 64u) / 64.0f + dsl::extract<3>(view);
                    if_(t >= 1.0f, [&] { t -= 1.0f; });
                    Float s = 1.0f - t;
                    image.write(pixel, dsl::make_float4(9.0f * s * t * t * t, 15.0f * s * s * t * t,
                                                        8.5f * s * s * s * t, 1.0f));
                });
        }};
}

double percentile(std::vector<double> values, double q) {
    std::sort(values.begin(), values.end());
    return values[std::min(values.size() - 1, static_cast<std::size_t>(std::ceil(q * values.size())) - 1)];
}
} // namespace

void Metrics::complete(std::expected<SubmissionProfile, Error> result, Clock::time_point start,
                       bool measure) {
    {
        std::scoped_lock lock{mutex};
        if (!result) {
            error = result.error().describe();
        } else if (expect_gpu &&
                   (!result->gpu_ms || !std::isfinite(*result->gpu_ms) || *result->gpu_ms <= 0)) {
            error = "backend did not provide valid GPU timestamps";
        } else {
            ++completed;
            Timing timing{result->gpu_ms.value_or(0), milliseconds(Clock::now() - start)};
            recent.push_back(timing);
            if (recent.size() > 120) {
                recent.pop_front();
            }
            if (measure) {
                measured.push_back(timing);
            }
        }
        --in_flight;
    }
    finished.notify_all();
    if (wake) {
        wake();
    }
}
void Metrics::wait_idle() {
    std::unique_lock lock{mutex};
    finished.wait(lock, [&] { return in_flight.load() == 0; });
}

struct Renderer::Impl {
    using Pipeline = decltype(require(std::declval<Device>().compile(fractal_kernel())));
    Pipeline pipeline;
    UniformValue<float4> camera;
    UniformValue<std::uint32_t> limit;
    double compile_ms;
    Impl(Device &device, const Options &options)
        : camera{device.create_uniform(float4{})}, limit{device.create_uniform(options.iterations)} {
        const auto start = Clock::now();
        pipeline = require(device.compile(fractal_kernel()));
        compile_ms = milliseconds(Clock::now() - start);
    }
};
Renderer::Renderer(Device selected, const Options &options)
    : device{std::move(selected)}, stream{require(device.create_stream())}, iterations{options.iterations},
      animate{!options.benchmark}, _impl{std::make_unique<Impl>(device, options)} {
    compile_ms = _impl->compile_ms;
    metrics->expect_gpu = device.capabilities().gpu_timing;
}
Renderer::~Renderer() = default;
void Renderer::resize(std::uint32_t width, std::uint32_t height) {
    if (texture.width() != width || texture.height() != height) {
        texture = device.create_texture2d<float4>(width, height);
    }
}

std::optional<Submission> Renderer::draw(const Swapchain *swapchain, bool measure) {
    const auto start = Clock::now();
    CommandEncoder encoder;
    require(encoder.update(_impl->camera, float4{static_cast<float>(center_x), static_cast<float>(center_y),
                                                 static_cast<float>(span / texture.width()), palette_phase}));
    require(encoder.update(_impl->limit, iterations));
    require(encoder.dispatch(_impl->pipeline(texture, _impl->camera, _impl->limit),
                             DispatchSize::two(texture.width(), texture.height()),
                             ThreadgroupSize::two(16, 8)));
    if (swapchain && !require(encoder.present(*swapchain, texture))) {
        return std::nullopt;
    }
    ++metrics->in_flight;
    auto submitted = stream.submit(std::move(encoder));
    if (!submitted) {
        --metrics->in_flight;
    }
    auto result = require(std::move(submitted));
    require(result.on_complete([metrics = metrics, start, measure](auto profile) {
        metrics->complete(std::move(profile), start, measure);
    }));
    return result;
}
void Renderer::advance(double seconds) {
    if (!animate) {
        return;
    }
    animation_time += seconds;
    // A closed, smooth 32-second tour; it never hits a zoom limit and stops.
    // Move toward Seahorse Valley before zooming deeply, then smoothly fly back out.
    const auto cycle = std::fmod(animation_time, 32.0) * (6.283185307179586 / 32.0);
    const auto zoom = .5 - .5 * std::cos(cycle);
    const auto travel = 1.0 - std::pow(1.0 - zoom, 4.0);
    span = 3.5 * std::exp(std::log(.008 / 3.5) * zoom);
    center_x = -.75 + (-.743643887 + .75) * travel;
    center_y = .131825904 * travel;
    palette_phase = static_cast<float>(std::fmod(animation_time * .04, 1.0));
}
void Renderer::reset() {
    center_x = -.75;
    center_y = 0;
    span = 3.5;
    animation_time = 0;
    palette_phase = 0;
    animate = true;
}

void report(Renderer &renderer) {
    std::vector<double> gpu, wall;
    {
        std::scoped_lock lock{renderer.metrics->mutex};
        if (!renderer.metrics->error.empty()) {
            throw std::runtime_error{renderer.metrics->error};
        }
        for (const auto &sample : renderer.metrics->measured) {
            if (renderer.metrics->expect_gpu) {
                gpu.push_back(sample.gpu_ms);
            }
            wall.push_back(sample.wall_ms);
        }
    }
    if (wall.empty()) {
        return;
    }
    std::cout << std::fixed << std::setprecision(3);
    if (!gpu.empty()) {
        std::cout << "GPU command-buffer ms: median=" << percentile(gpu, .5)
                  << " p95=" << percentile(gpu, .95) << "\nGPU throughput: "
                  << (static_cast<double>(renderer.texture.width()) * renderer.texture.height() /
                      percentile(gpu, .5) / 1000.0)
                  << " Mpixel/s\n";
    } else {
        std::cout << "GPU command-buffer ms: unavailable (host backend)\n";
    }
    std::cout << "Record/submit-to-complete ms: median=" << percentile(wall, .5)
              << " p95=" << percentile(wall, .95) << "; samples=" << wall.size() << '\n';
}
int benchmark(Renderer &renderer, const Options &options) {
    renderer.resize(options.width, options.height);
    std::cout << renderer.device.name() << "; " << options.width << 'x' << options.height
              << "; max_iterations=" << options.iterations << "; FP32 safe math; group=16x8"
              << "\nCompile: " << renderer.compile_ms << " ms; warmup=" << options.warmup << std::endl;
    for (std::uint32_t i = 0; i < options.warmup + options.frames; ++i) {
        auto submitted = renderer.draw(nullptr, i >= options.warmup);
        require(submitted->wait());
        renderer.metrics->wait_idle();
    }
    report(renderer);
    // Read back once, outside all frame measurements, to catch missing or invalid writes.
    const auto start = Clock::now();
    CommandEncoder encoder;
    auto readback = require(encoder.download(renderer.texture));
    require(require(renderer.stream.submit(std::move(encoder))).wait());
    auto pixels = require(readback.wait());
    const auto readback_ms = milliseconds(Clock::now() - start);
    double checksum = 0;
    for (const auto &pixel : pixels) {
        for (unsigned channel = 0; channel < 4; ++channel) {
            if (!std::isfinite(pixel[channel]) || pixel[channel] < 0 || pixel[channel] > 1.01f) {
                throw std::runtime_error{"invalid fractal pixel"};
            }
        }
        if (pixel[3] != 1.0f) {
            throw std::runtime_error{"fractal pixel was not written"};
        }
        checksum += pixel[0] + 2.0 * pixel[1] + 3.0 * pixel[2];
    }
    std::cout << "Explicit readback: " << readback_ms << " ms; pixel checksum=" << checksum << '\n';
    return 0;
}

} // namespace runes::examples::fractal
