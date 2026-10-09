#include "../src/gui/presenter.hpp"
#include <array>
#include <iostream>
#include <latch>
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
struct Probe {
    bool available{true}, accept{true}, fail{}, destroyed{}, destroyed_on_ui{};
    std::thread::id ui{std::this_thread::get_id()};
    std::vector<std::uint8_t> colors;
    WindowSize size;
};
class Native final : public window_detail::NativePresenter {
    Probe &_probe;

  public:
    explicit Native(Probe &probe) : _probe(probe) {}
    ~Native() override {
        _probe.destroyed = true;
        _probe.destroyed_on_ui = std::this_thread::get_id() == _probe.ui;
    }
    bool available() const noexcept override { return _probe.available; }
    std::expected<bool, Error> present(std::span<const std::uint8_t> pixels, WindowSize size) override {
        check(std::this_thread::get_id() == _probe.ui, "painting escaped the UI thread");
        if (_probe.fail) return failure("native paint failed");
        if (!_probe.accept) return false;
        _probe.colors.push_back(pixels[0]);
        _probe.size = size;
        check(pixels[3] == 255, "presentation lost opaque alpha");
        return true;
    }
};
void contracts() {
    Probe probe;
    WindowSize drawable{4, 3};
    auto presenter = std::make_shared<window_detail::Presenter>(
        NativeSurface{}, [&] { return drawable; }, std::make_unique<Native>(probe));
    check(!presenter->configure({0, 1}), "zero extent configured");
    require(presenter->configure({2, 2, false, 3}));
    check(probe.colors.empty(), "configuration painted outside event polling");
    require(presenter->poll());
    check(probe.colors == std::vector<std::uint8_t>{0}, "initial black frame missing");
    auto first = require(presenter->reserve({1, 1}));
    auto second = require(presenter->reserve({1, 1}));
    check(first && second && !require(presenter->reserve({1, 1})), "frame capacity exceeded buffer_count");
    first.reset(); // Abandoned encoder releases its reservation without a UI wait.
    first = require(presenter->reserve({1, 1}));
    check(bool(first), "abandoned reservation did not free capacity");
    first->pixels = {17, 0, 0, 255};
    second->pixels = {31, 0, 0, 255};
    bool wrong_thread = false;
    std::thread worker([&] {
        wrong_thread = !presenter->reserve({1, 1}) && !presenter->configure({1, 1});
        require(presenter->enqueue(first));
        require(presenter->enqueue(second));
    });
    worker.join();
    check(wrong_thread && probe.colors.size() == 1, "handoff painted or accepted UI operations on a worker");
    check(!presenter->enqueue(first), "reservation was handed off twice");
    first.reset();
    second.reset();
    probe.accept = false;
    require(presenter->poll());
    check(probe.colors.size() == 1, "busy native buffers painted a frame");
    probe.accept = true;
    require(presenter->poll());
    check(probe.colors == std::vector<std::uint8_t>{0, 17, 31}, "frame order changed");
    drawable = {7, 5};
    presenter->invalidate();
    require(presenter->poll());
    check(probe.colors.back() == 31 && probe.size == drawable, "resize/expose lost the retained frame");
    drawable = {};
    check(!require(presenter->reserve({1, 1})), "hidden or minimized target acquired a frame");
    drawable = {4, 3};
    probe.available = false;
    check(!require(presenter->reserve({1, 1})), "unavailable native slot acquired a frame");
    probe.available = true;
    auto corrupt = require(presenter->reserve({1, 1}));
    corrupt->pixels.clear();
    check(!presenter->enqueue(corrupt), "short frame storage accepted");
    corrupt.reset();
    auto failed = require(presenter->reserve({1, 1}));
    failed->pixels = {99, 0, 0, 255};
    require(presenter->enqueue(failed));
    failed.reset();
    probe.fail = true;
    auto result = presenter->poll();
    check(!result && result.error().message == "native paint failed", "native painting error escaped event polling");
    probe.fail = false;
    presenter->invalidate();
    require(presenter->poll());
    check(probe.colors.back() == 31, "failed paint replaced the retained successful frame");
    auto late = require(presenter->reserve({1, 1}));
    late->pixels = {101, 0, 0, 255};
    std::latch released{1};
    std::thread delayed([target = presenter, late, &released] {
        released.wait();
        require(target->enqueue(late)); // Closing cancels late worker handoffs.
    });
    presenter->close();
    check(presenter->closed() && !require(presenter->reserve({1, 1})) && probe.destroyed && probe.destroyed_on_ui,
          "close did not cancel reservations and destroy native state on the UI thread");
    presenter.reset();
    released.count_down();
    delayed.join();
}
} // namespace
int main() {
    try {
        contracts();
        std::cout << "Presenter frame, thread and close contracts passed\n";
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
