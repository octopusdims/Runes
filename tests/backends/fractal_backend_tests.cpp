#include "../../examples/fractal/fractal.hpp"
#include "../common/backend_device.hpp"
#ifdef RUNES_TEST_METAL
#include <runes/backends/metal.hpp>
#endif
#include <array>
#include <cmath>
#include <iostream>

using namespace runes;
using namespace runes::examples::fractal;
namespace {
void completion_order() {
    Metrics metrics;
    metrics.in_flight = 1;
    bool woke_while_pending = false;
    metrics.wake = [&] { woke_while_pending = metrics.in_flight.load() == 1; };
    metrics.complete(SubmissionProfile{}, Clock::now(), false);
    metrics.wait_idle();
    if (!woke_while_pending || metrics.in_flight != 0) {
        throw std::runtime_error{"fractal became idle before its window wakeup completed"};
    }
}
std::vector<float4> render(Device device, double x, double y, double span) {
    Options options;
    options.benchmark = true;
    options.iterations = 8;
    Renderer renderer{std::move(device), options};
    renderer.center_x = x;
    renderer.center_y = y;
    renderer.span = span;
    renderer.resize(17, 19);
    auto submission = renderer.draw(nullptr, false);
    require(submission->wait());
    renderer.metrics->wait_idle();
    CommandEncoder encoder;
    auto readback = require(encoder.download(renderer.texture));
    require(require(renderer.stream.submit(std::move(encoder))).wait());
    return require(readback.wait());
}
float4 reference(unsigned ix, unsigned iy, double center_x, double center_y, double span) {
    const auto scale = static_cast<float>(span / 17);
    const auto cx = (static_cast<float>(ix) + .5f - 8.5f) * scale + static_cast<float>(center_x);
    const auto cy = (static_cast<float>(iy) + .5f - 9.5f) * scale + static_cast<float>(center_y);
    float x = 0, y = 0, xx = 0, yy = 0;
    unsigned count = 0;
    while (count < 8 && xx + yy <= 4) {
        const auto next_y = 2 * x * y + cy;
        x = xx - yy + cx;
        y = next_y;
        xx = x * x;
        yy = y * y;
        ++count;
    }
    if (count == 8) {
        return {.005f, .008f, .018f, 1};
    }
    const auto t = static_cast<float>(count % 64) / 64;
    const auto s = 1 - t;
    return {9 * s * t * t * t, 15 * s * s * t * t, 8.5f * s * s * s * t, 1};
}
void compare(const std::vector<float4> &a, const std::vector<float4> &b) {
    if (a.size() != b.size()) {
        throw std::runtime_error{"fractal extent mismatch"};
    }
    for (std::size_t i = 0; i < a.size(); ++i) {
        for (unsigned c = 0; c < 4; ++c) {
            if (!std::isfinite(a[i][c]) || std::abs(a[i][c] - b[i][c]) > 1e-6f) {
                throw std::runtime_error{"fractal pixel mismatch at " + std::to_string(i)};
            }
        }
    }
}
} // namespace
int main(int argc, char **argv) {
    try {
        completion_order();
        auto cpu = interpreter::create_device();
        auto gpu = tests::create_device(argc > 1 ? argv[1] : "");
        if (!gpu) {
            std::cerr << gpu.error().describe() << '\n';
            return gpu.error().code == ErrorCode::backend_unavailable ? 77 : 1;
        }
        const std::array<std::array<double, 3>, 3> views{{{-.75, 0, 3.5}, {.32, .04, .3}, {-1.1, .2, .6}}};
        for (const auto &view : views) {
            auto pixels = render(cpu, view[0], view[1], view[2]);
            std::vector<float4> expected;
            for (unsigned y = 0; y < 19; ++y) {
                for (unsigned x = 0; x < 17; ++x) {
                    expected.push_back(reference(x, y, view[0], view[1], view[2]));
                }
            }
            compare(pixels, expected);
            compare(render(*gpu, view[0], view[1], view[2]), pixels);
        }
        std::cout << "fractal reference/backend parity passed for three FP32 views\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
