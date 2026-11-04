#include <runes/backends/cpu.hpp>
#include <runes/runtime/rhi/presentation_interface.hpp>
#include <runes/runtime/rhi/completion_source.hpp>
#include <atomic>
#include <chrono>
#include <iostream>
#include <limits>
#include <stdexcept>

using namespace runes;
namespace {
void check(bool value, const char *message) {
    if (!value) throw std::runtime_error(message);
}
template <typename T> T require(std::expected<T, Error> value) {
    if (!value) throw std::runtime_error(value.error().describe());
    if constexpr (!std::is_void_v<T>) return std::move(*value);
}
class Target final : public detail::PresentationTarget {
  public:
    std::atomic_bool stopped{};
    bool available{true}, fail{}, invalid_frame{};
    std::vector<std::shared_ptr<const detail::PresentationFrame>> frames;
    std::vector<std::weak_ptr<detail::PresentationFrame>> reservations;
    std::expected<void, Error> configure(SwapchainOptions) override { return {}; }
    std::expected<std::shared_ptr<detail::PresentationFrame>, Error> reserve(detail::FrameExtent extent) override {
        if (!available || stopped) return std::shared_ptr<detail::PresentationFrame>{};
        auto frame = std::make_shared<detail::PresentationFrame>();
        frame->extent = extent;
        frame->pixels.resize(std::size_t(extent.width) * extent.height * 4);
        if (invalid_frame) frame->pixels.clear();
        reservations.push_back(frame);
        return frame;
    }
    std::expected<void, Error> enqueue(std::shared_ptr<const detail::PresentationFrame> frame) override {
        if (stopped) return {};
        if (fail) return std::unexpected(Error{.code = ErrorCode::execution_failed, .message = "handoff failed"});
        frames.push_back(std::move(frame));
        return {};
    }
    bool closed() const noexcept override { return stopped.load(); }
};
void contracts() {
    auto device = require(cpu::create_device({.worker_threads = 2}));
    auto target = std::make_shared<Target>();
    NativeSurface surface{.kind = SurfaceKind::win32_window, .handle = target.get(), .presentation = target};
    if (!device.capabilities().presentation) {
        check(!device.create_swapchain(surface), "unsupported platform created a CPU swapchain");
        return;
    }
    check(!device.capabilities().native_graphics && !device.capabilities().gpu_timing, "CPU advertised GPU facilities");
    check(!device.create_swapchain({.kind = surface.kind, .handle = surface.handle}),
          "raw native handle accepted without presentation bridge");
    auto chain = require(device.create_swapchain(surface, {2, 1, false, 3}));
    auto stream = require(device.create_stream());
    auto texture = device.create_texture2d<float4>(2, 1);
    Kernel2D fill = [](TextureWrite<float4> output) {
        output.write(dsl::make_uint2(dispatch_id().x, dispatch_id().y), dsl::def(float4{0.5f, 0.25f, 1.5f, 0.f}));
    };
    auto pipeline = require(device.compile(fill));
    const std::array<float4, 2> changed{
        float4{-1, std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN(), 0},
        float4{0, 0, 0, 0}};
    CommandEncoder commands;
    require(commands.dispatch(pipeline(texture), DispatchSize::two(2, 1)));
    check(require(commands.present(chain, texture)), "first CPU frame not recorded");
    require(commands.upload(texture, std::span{changed}));
    check(require(commands.present(chain, texture)), "second CPU frame not recorded");
    auto readback = require(commands.download(texture));
    auto submission = require(stream.submit(std::move(commands)));
    check(submission.wait_for(std::chrono::seconds(5)), "CPU completion waited for UI painting");
    require(submission.wait());
    check(target->frames.size() == 2 &&
              target->frames[0]->pixels == std::vector<std::uint8_t>{128, 64, 255, 255, 128, 64, 255, 255},
          "dispatch, present and overwrite were reordered or quantized incorrectly");
    check(target->frames[1]->pixels == std::vector<std::uint8_t>{0, 255, 0, 255, 0, 0, 0, 255},
          "non-finite presentation conversion changed");
    check(require(readback.wait())[0][0] == -1, "present mutated its source texture");
    require(texture.upload(std::span{changed}));
    check(target->frames[0]->pixels[0] == 128, "source texture reuse changed an owned pending frame");
    target->available = false;
    CommandEncoder full;
    check(!require(full.present(chain, texture)) && full.empty(), "unavailable reservation recorded work");
    target->available = true;
    target->fail = true;
    CommandEncoder failed;
    check(require(failed.present(chain, texture)), "failed handoff was not recorded");
    auto error = require(stream.submit(std::move(failed))).wait();
    check(!error && error.error().message == "handoff failed", "handoff error did not reach Submission");
    target->fail = false;
    target->invalid_frame = true;
    CommandEncoder invalid;
    check(require(invalid.present(chain, texture)), "invalid reservation test not recorded");
    check(!require(stream.submit(std::move(invalid))).wait(), "malformed reservation was executed");
    target->invalid_frame = false;
    detail::CompletionSource failed_gate{require(device.implementation()->create_completion_source())};
    CommandEncoder dependency_failure;
    require(dependency_failure.wait(failed_gate.submission().event()));
    check(require(dependency_failure.present(chain, texture)), "dependency failure frame not recorded");
    auto blocked = require(stream.submit(std::move(dependency_failure)));
    failed_gate.finish(std::unexpected(Error{.code = ErrorCode::execution_failed, .message = "dependency failed"}));
    check(!blocked.wait() && target->frames.size() == 2 && target->reservations.back().expired(),
          "failed dependency did not propagate or release its frame reservation");
    detail::CompletionSource gate{require(device.implementation()->create_completion_source())};
    CommandEncoder closing;
    require(closing.wait(gate.submission().event()));
    check(require(closing.present(chain, texture)), "closing frame not recorded");
    auto delayed = require(stream.submit(std::move(closing)));
    target->stopped = true;
    gate.finish();
    require(delayed.wait());
    check(target->frames.size() == 2, "closed target painted a delayed frame");
    CommandEncoder closed;
    check(!require(closed.present(chain, texture)), "closed target acquired a frame");
}
} // namespace
int main() {
    try {
        contracts();
        std::cout << "CPU presentation contracts passed without GUI dependencies\n";
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
