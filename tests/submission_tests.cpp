#include <runes/interpreter.hpp>
#ifdef RUNES_TEST_METAL
#include <runes/metal.hpp>
#endif

#include <atomic>
#include <barrier>
#include <cmath>
#include <iostream>
#include <thread>

using namespace runes;
namespace {
void check(bool value, const char *message) {
    if (!value) {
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

void completion_contract() {
    auto state = std::make_shared<detail::Completion>();
    int callbacks = 0;
    state->on_complete([&](auto result) {
        if (result && result->gpu_ms == 2.0) {
            ++callbacks;
        }
        // Reentrant registration must not deadlock on an internal lock.
        state->on_complete([&](auto) { ++callbacks; });
    });
    state->on_complete([](auto) { throw std::runtime_error{"a user callback threw"}; });
    state->on_complete([&](auto) { ++callbacks; });
    check(!state->ready(), "unfinished completion is ready");
    state->finish({}, 2.0);
    state->finish({}, 3.0);
    check(callbacks == 3 && state->ready(), "callbacks are not exactly once or exceptions escaped");
    const auto profile = require(state->profile());
    check(profile.gpu_ms == 2.0 && profile.elapsed_ms >= 0, "completion profile changed after publication");
    state->on_complete([&](auto) { ++callbacks; });
    check(callbacks == 4, "late callback was lost");

    auto released = std::make_shared<detail::Completion>();
    std::weak_ptr<detail::Completion> weak = released;
    bool last_notified = false;
    released->on_complete([&](auto) { released.reset(); });
    released->on_complete([&](auto) { last_notified = true; });
    released->finish();
    check(last_notified && weak.expired(), "callback handle release lost notifications or retained completion");

    auto a = std::make_shared<detail::Completion>();
    auto b = std::make_shared<detail::Completion>();
    auto joined = std::make_shared<detail::Completion>();
    joined->dependencies = {a, b};
    bool failed = false;
    joined->on_complete(
        [&](auto result) { failed = !result && result.error().message == "dependency failed"; });
    joined->finish(); // Simulates GPU completion before its dependencies' host handlers.
    check(!joined->ready(), "dependency completion was not awaited");
    a->finish();
    check(!joined->ready(), "join ignored a pending dependency");
    b->finish(std::unexpected(Error{.code = ErrorCode::execution_failed, .message = "dependency failed"}));
    check(joined->ready() && !joined->wait() && !joined->profile() && failed,
          "dependency errors differ between wait/profile/callback");

    for (int round = 0; round < 16; ++round) {
        auto raced = std::make_shared<detail::Completion>();
        std::atomic<unsigned> called{0};
        std::barrier start{9};
        std::vector<std::thread> workers;
        for (unsigned i = 0; i < 8; ++i) {
            workers.emplace_back([&] {
                start.arrive_and_wait();
                for (unsigned n = 0; n < 64; ++n) {
                    raced->on_complete([&](auto) { ++called; });
                }
            });
        }
        start.arrive_and_wait();
        raced->finish();
        for (auto &worker : workers) {
            worker.join();
        }
        check(called == 512, "registration racing with completion lost or duplicated a callback");
    }
}

void backend_contract(Device device) {
    check(!Submission{}.profile(), "empty submission has a profile");
    check(!Submission{}.on_complete([](auto) {}), "empty submission accepted a callback");
    auto output = device.create_buffer<std::uint32_t>(64);
    Kernel1D fill = [](BufferWrite<std::uint32_t> out) { out.write(dispatch_id().x, 23u); };
    auto kernel = require(device.compile(fill));
    auto stream = require(device.create_stream());
    CommandEncoder encoder;
    require(encoder.dispatch(kernel(output), 64, 16));
    auto readback = require(encoder.download(output));
    auto submitted = require(stream.submit(std::move(encoder)));
    check(!submitted.on_complete({}), "empty callback accepted");
    std::promise<bool> notified;
    auto notification = notified.get_future();
    require(submitted.on_complete([&](auto profile) {
        auto values = readback.wait();
        notified.set_value(profile && values && values->front() == 23 && values->back() == 23);
    }));
    require(submitted.wait());
    check(notification.get(), "callback fired before readback was available");
    auto profile = require(submitted.profile());
    check(std::isfinite(profile.elapsed_ms) && profile.elapsed_ms >= 0, "invalid host profile");
    if (device.capabilities().gpu_timing) {
        check(profile.gpu_ms && std::isfinite(*profile.gpu_ms) && *profile.gpu_ms > 0, "missing GPU profile");
    } else {
        check(!profile.gpu_ms, "host backend fabricated GPU timing");
    }
    bool late = false;
    require(submitted.on_complete([&](auto status) { late = status.has_value(); }));
    check(late, "already-completed submission did not notify inline");
    require(stream.synchronize());
}
} // namespace

int main(int argc, char **argv) {
    try {
        completion_contract();
        if (argc > 1 && std::string_view{argv[1]} == "--metal") {
#ifdef RUNES_TEST_METAL
            auto device = metal::create_device();
            if (!device) {
                return 77;
            }
            backend_contract(std::move(*device));
#else
            return 77;
#endif
        } else {
            backend_contract(interpreter::create_device());
        }
        std::cout << "submission profiling/callback tests passed\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
