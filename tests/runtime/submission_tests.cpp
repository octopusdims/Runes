#include "../common/backend_device.hpp"
#include <runes/runtime/rhi/completion_source.hpp>
#ifdef RUNES_TEST_METAL
#include <runes/backends/metal.hpp>
#endif

#include <atomic>
#include <barrier>
#include <chrono>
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

void resource_derivation(const Device &device) {
    struct Marker final : rhi::ExtensionCommand {
        mutable unsigned enumerations{};
        std::shared_ptr<rhi::BufferState> buffer;
        std::vector<rhi::ResourceUsage> resource_usages() const override {
            ++enumerations;
            return {{buffer, runes::ResourceAccess::read}};
        }
        std::expected<void, Error> validate(DeviceId) const override { return {}; }
        std::expected<void, Error> encode(const rhi::NativeCommandContext &) const override { return {}; }
    };
    auto finish = [&](auto &&wait) {
        const auto status = wait();
        if (device.implementation()->kind() == rhi::BackendKind::interpreter)
            check(!status && status.error().code == ErrorCode::unsupported,
                  "interpreter extension rejection changed");
        else require(status);
    };
    auto marker = std::make_shared<Marker>();
    marker->buffer = device.create_buffer<float>(1).state();
    CommandEncoder commands;
    require(commands.append_extension(marker));
    check(marker->enumerations == 0, "recording derived resource metadata prematurely");
    const auto submitted = require(device.submit(std::move(commands)));
    finish([&] { return submitted.wait(); });
    check(marker->enumerations == 1, "submission enumerated extension resources more than once");
    rhi::CommandList direct;
    direct.commands.emplace_back(marker);
    // Caller-provided metadata is deliberately ignored by the RHI entry point.
    direct.usages.push_back({});
    const auto stream = require(device.implementation()->default_stream());
    const auto direct_work = require(rhi::submit_commands(device.implementation(), stream, std::move(direct)));
    finish([&] { return direct_work->wait(); });
    check(marker->enumerations == 2, "direct RHI submission did not derive resources exactly once");

    auto foreign = interpreter::create_device();
    const auto foreign_stream = require(foreign.implementation()->default_stream());
    auto readback = std::make_shared<rhi::ReadbackState>();
    rhi::CommandList wrong_stream;
    wrong_stream.commands.emplace_back(marker);
    wrong_stream.commands.emplace_back(rhi::BufferDownloadCommand{marker->buffer, 0, readback});
    const auto rejected = rhi::submit_commands(device.implementation(), foreign_stream, std::move(wrong_stream));
    check(!rejected && rejected.error().code == ErrorCode::invalid_binding && marker->enumerations == 2,
          "submission to another device's stream reached resource derivation");
    check(readback->completion && readback->completion->ready() && !readback->completion->wait(),
          "wrong-stream rejection stranded its readback");
}

void host_producer_contract(const Device &device) {
    auto stream = require(device.create_stream());
    auto buffer = device.create_uninitialized_buffer<float>(4);
    rhi::CompletionSource producer{require(device.implementation()->create_completion_source())};
    require(stream.wait(producer.submission().event()));
    CommandEncoder commands;
    const std::array<float,4> data{1,2,3,4};
    require(commands.upload(buffer, std::span{data}));
    auto readback = require(commands.download(buffer));
    auto submitted = require(stream.submit(std::move(commands)));
    check(!submitted.wait_for(std::chrono::milliseconds{20}), "host producer did not gate device completion");
    producer.finish(); producer.finish(std::unexpected(Error{.message="duplicate finish"}));
    require(submitted.wait());
    check(require(readback.wait())[3] == 4, "host producer did not release retained device work");

    Submission abandoned;
    {
        rhi::CompletionSource source{require(device.implementation()->create_completion_source())};
        abandoned = require(stream.wait(source.submission().event()));
        check(!abandoned.ready(), "pending producer published early");
    }
    check(abandoned.wait_for(std::chrono::seconds{5}), "abandoned producer stranded device work");
    check(!abandoned.wait(), "abandoned producer lost its failure");
}

void completion_contract() {
    auto producer = std::make_shared<rhi::Completion>();
    std::weak_ptr<rhi::Completion> previous = producer;
    auto consumer = std::make_shared<rhi::Completion>();
    consumer->dependencies.push_back(producer);
    consumer->finish();
    check(!consumer->ready(), "dependency join published before its producer");
    producer->finish(); producer.reset();
    require(consumer->wait());
    check(previous.expired(), "finished event retains an upstream completion chain");
    auto state = std::make_shared<rhi::Completion>();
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

    auto released = std::make_shared<rhi::Completion>();
    std::weak_ptr<rhi::Completion> weak = released;
    bool last_notified = false;
    released->on_complete([&](auto) { released.reset(); });
    released->on_complete([&](auto) { last_notified = true; });
    released->finish();
    check(last_notified && weak.expired(), "callback handle release lost notifications or retained completion");

    auto a = std::make_shared<rhi::Completion>();
    auto b = std::make_shared<rhi::Completion>();
    auto joined = std::make_shared<rhi::Completion>();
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
        auto raced = std::make_shared<rhi::Completion>();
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

void timed_completion_contract() {
    using namespace std::chrono_literals;
    using Clock = std::chrono::steady_clock;
    check(!Submission{}.wait_for(5s), "empty submission reported completion");

    auto state = std::make_shared<rhi::Completion>();
    check(!state->wait_for(0ns) && !state->wait_for(-1ns), "nonpositive timeout ignored pending work");
    const auto timeout_start = Clock::now();
    check(!state->wait_for(10ms), "timed wait reported unfinished work as complete");
    check(Clock::now() - timeout_start >= 10ms, "timed wait returned before its timeout");

    // A long deadline makes this catch fixed sleeping while allowing scheduler
    // variation. Completion must wake the waiter instead of consuming its budget.
    const auto wake_start = Clock::now();
    std::jthread producer{[state] {
        std::this_thread::sleep_for(20ms);
        state->finish();
    }};
    check(state->wait_for(5s), "completion did not wake timed wait");
    check(Clock::now() - wake_start < 5s, "timed wait slept after completion was published");
    require(state->wait());
    check(state->wait_for(0ns) && state->wait_for(-1ns), "completed work was not immediately ready");

    auto failed = std::make_shared<rhi::Completion>();
    failed->finish(std::unexpected(Error{.code = ErrorCode::execution_failed, .message = "timed failure"}));
    check(failed->wait_for(0ns), "failed work was not ready");
    const auto failure = failed->wait();
    check(!failure && failure.error().message == "timed failure", "timed wait consumed an execution error");

    auto dependency = std::make_shared<rhi::Completion>();
    auto joined = std::make_shared<rhi::Completion>();
    joined->dependencies = {dependency};
    joined->finish();
    check(!joined->wait_for(0ns), "timed wait ignored an unpublished dependency");
    dependency->finish();
    check(joined->wait_for(0ns), "dependency publication did not finish timed wait");
}

void backend_contract(Device device) {
    check(!Submission{}.profile(), "empty submission has a profile");
    check(!Submission{}.on_complete([](auto) {}), "empty submission accepted a callback");
    auto output = device.create_buffer<std::uint32_t>(64);
    Kernel1D fill = [](BufferWrite<std::uint32_t> out) {
        set_block_size(16);
        out.write(dispatch_id().x, 23u);
    };
    auto kernel = require(device.compile(fill));
    auto stream = require(device.create_stream());
    CommandEncoder encoder;
    require(encoder.dispatch(kernel(output), 64));
    auto readback = require(encoder.download(output));
    auto submitted = require(stream.submit(std::move(encoder)));
    check(!submitted.on_complete({}), "empty callback accepted");
    std::promise<bool> notified;
    auto notification = notified.get_future();
    require(submitted.on_complete([&](auto profile) {
        auto values = readback.wait();
        notified.set_value(profile && values && values->front() == 23 && values->back() == 23);
    }));
    check(submitted.wait_for(std::chrono::seconds{5}), "backend completion exceeded timed wait");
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
        timed_completion_contract();
        auto device = tests::create_device(argc > 1 ? argv[1] : "");
        if (!device) {
            std::cerr << device.error().describe() << '\n';
            return device.error().code == ErrorCode::backend_unavailable ? 77 : 1;
        }
        host_producer_contract(*device);
        resource_derivation(*device);
        backend_contract(std::move(*device));
        std::cout << "submission profiling/callback tests passed\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
