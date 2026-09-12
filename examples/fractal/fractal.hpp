#pragma once

#include <runes/runtime.hpp>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <functional>
#include <mutex>
#include <optional>
#include <stdexcept>

namespace runes::examples::fractal {

using Clock = std::chrono::steady_clock;
template <typename T> T require(std::expected<T, Error> result) {
    if (!result) {
        throw std::runtime_error{result.error().describe()};
    }
    return std::move(*result);
}
inline void require(std::expected<void, Error> result) {
    if (!result) {
        throw std::runtime_error{result.error().describe()};
    }
}
inline double milliseconds(Clock::duration duration) {
    return std::chrono::duration<double, std::milli>{duration}.count();
}

struct Options {
    std::uint32_t width{960}, height{640}, iterations{256};
    std::uint32_t frames{0}, warmup{10};
    bool benchmark{false}, help{false}, vsync{false};
    bool validation{false};
    std::string backend;
};
struct Timing {
    double gpu_ms, wall_ms;
};
struct Metrics {
    std::mutex mutex;
    std::condition_variable finished;
    std::deque<Timing> recent;
    std::vector<Timing> measured;
    std::atomic<unsigned> in_flight{0};
    std::uint64_t completed{0};
    std::string error;
    bool expect_gpu{false};
    // Set before rendering starts; callbacks never access window objects directly.
    std::function<void()> wake;
    void complete(std::expected<SubmissionProfile, Error> result, Clock::time_point start, bool measure);
    void wait_idle();
};

struct Renderer {
    Device device;
    Stream stream;
    Texture2D<float4> texture;
    std::shared_ptr<Metrics> metrics{std::make_shared<Metrics>()};
    double compile_ms{};
    double center_x{-0.75}, center_y{0}, span{3.5};
    float resolution_scale{1.0f};
    std::uint32_t iterations;
    bool animate{true};
    double animation_time{3.0};
    float palette_phase{0};
    explicit Renderer(Device selected, const Options &options);
    ~Renderer();
    void resize(std::uint32_t width, std::uint32_t height);
    std::optional<Submission> draw(const Swapchain *swapchain, bool measure);
    void advance(double seconds);
    void reset();

  private:
    struct Impl;
    std::unique_ptr<Impl> _impl;
};

void report(Renderer &renderer);
int benchmark(Renderer &renderer, const Options &options);
int run_window(std::unique_ptr<Renderer> renderer, Options options);

} // namespace runes::examples::fractal
