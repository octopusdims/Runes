#include <runes/interop/access.hpp>
#include "interop/registry.hpp"
#include <runes/backends/interpreter.hpp>
#include <runes/runtime/rhi/device_interface.hpp>

#include <array>
#include <atomic>
#include <barrier>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <thread>

using namespace runes;
using Access = runes::interop::detail::InteropAccess;
static_assert(interop::BufferElement<float> && interop::BufferElement<std::uint32_t>);
static_assert(!interop::BufferElement<float2> && !interop::BufferElement<std::int32_t>);
static_assert(!interop::BufferElement<double> && !interop::BufferElement<bool>);
static_assert(!interop::BufferElement<const float> && !interop::BufferElement<float&>);

namespace {
void check(bool result, const char* message) { if (!result) throw std::runtime_error(message); }
template<class T> T require(std::expected<T, Error> value) {
    if (!value) throw std::runtime_error(value.error().describe());
    return std::move(*value);
}
void require(std::expected<void, Error> value) {
    if (!value) throw std::runtime_error(value.error().describe());
}
Error failure() { return {.code = ErrorCode::execution_failed, .message = "controlled external failure"}; }

struct Marker final : rhi::ExtensionCommand {
    DeviceId device{};
    bool reject{};
    bool fail_usage_allocation{};
    std::vector<rhi::ResourceUsage> uses;
    std::vector<std::shared_ptr<rhi::Completion>> signals;
    std::vector<rhi::ResourceUsage> resource_usages() const override {
        if (fail_usage_allocation) throw std::bad_alloc{};
        return uses;
    }
    std::expected<void, Error> validate(DeviceId id) const override {
        if (id != device || reject) return std::unexpected(failure());
        for (const auto& signal : signals)
            if (auto valid = Access::validate_completion(signal, id); !valid) return valid;
        return {};
    }
    std::expected<void, Error> encode(const rhi::NativeCommandContext &) const override { return {}; }
};

struct Capture {
    rhi::CommandList list;
    unsigned enqueues{};
};
struct CaptureStream final : rhi::StreamImpl {
    std::shared_ptr<Capture> capture;
    CaptureStream(DeviceId id, std::shared_ptr<Capture> captured)
        : rhi::StreamImpl{id}, capture{std::move(captured)} {}

  private:
    std::expected<std::shared_ptr<rhi::Completion>, Error> enqueue_prepared(rhi::CommandList list) override {
        capture->list = std::move(list);
        ++capture->enqueues;
        auto completion = std::make_shared<rhi::Completion>();
        completion->device_id = device_id();
        completion->dependencies = capture->list.waits;
        completion->finish();
        return completion;
    }
};
struct CaptureDevice final : rhi::DeviceImpl {
    std::shared_ptr<Capture> capture{std::make_shared<Capture>()};
    rhi::BackendKind kind() const noexcept override { return rhi::BackendKind::custom; }
    std::string name() const override { return "interop command capture"; }
    DeviceCapabilities capabilities() const noexcept override { return {}; }
    std::shared_ptr<rhi::BufferState> create_buffer(rhi::BufferDesc) override { return {}; }
    std::shared_ptr<rhi::TextureState> create_texture(rhi::TextureDesc) override { return {}; }
    std::shared_ptr<rhi::SamplerState> create_sampler(rhi::Filter, rhi::AddressMode, rhi::AddressMode) override {
        return {};
    }
    std::expected<std::shared_ptr<rhi::StreamImpl>, Error> create_stream() override {
        return std::make_shared<CaptureStream>(device_id(), capture);
    }
    std::expected<std::shared_ptr<rhi::PipelineImpl>, Error> compile_impl(const rhi::ComputeCompileRequest &) override {
        return std::unexpected(Error{.code = ErrorCode::unsupported, .message = "capture only"});
    }
};
struct Point final : rhi::Completion {
    // Different logical status dependencies can describe the same native point.
    std::uint64_t native_handle{1}, native_value{7};
    std::shared_ptr<void> owner;
};
std::shared_ptr<Point> point(DeviceId device, const interop::ProducerStatus &status,
                             std::span<const std::shared_ptr<rhi::Completion>> predecessors = {}) {
    auto result = std::make_shared<Point>();
    result->device_id = device;
    result->dependencies.push_back(Access::completion(status));
    result->dependencies.insert(result->dependencies.end(), predecessors.begin(), predecessors.end());
    result->finish();
    return result;
}
std::shared_ptr<Marker> marker(DeviceId device) {
    auto result = std::make_shared<Marker>(); result->device = device; return result;
}

void buffer_contracts() {
    auto device = interpreter::create_device();
    auto other = interpreter::create_device();
    auto f = device.create_buffer<float>(3);
    auto u = device.create_buffer<std::uint32_t>(0);
    auto read = require(interop::use(f, runes::ResourceAccess::read));
    auto write = require(interop::use(f, runes::ResourceAccess::write));
    auto empty = require(interop::use(u, runes::ResourceAccess::read));
    check(empty.valid(), "valid zero-length storage rejected");
    check(!interop::use(Buffer<float>{}, runes::ResourceAccess::read), "empty handle accepted");
    check(!interop::use(f, static_cast<runes::ResourceAccess>(255)), "invalid access accepted");
    check(!Access::wrap_buffer<std::uint32_t>(f.state()), "wrong typed wrapping accepted");
    const std::array duplicate{read, write, read};
    auto merged = require(Access::normalize_uses(device.id(), duplicate));
    check(merged.size() == 1 && merged[0].access() == runes::ResourceAccess::read_write,
          "duplicate reads/writes did not merge into one read_write");
    check(!Access::normalize_uses(other.id(), duplicate), "same-backend different device accepted");
    rhi::CommandList list;
    list.usages.push_back(Access::resource_usages(merged));
    rhi::build_dependencies(list);
    check(list.dependencies.empty(), "merged alias produced self-dependency");
    list.usages.push_back(Access::resource_usages(merged));
    rhi::build_dependencies(list);
    check(list.dependencies.size() == 1 && list.dependencies[0].before == 0 &&
          list.dependencies[0].after == 1, "real inter-command hazard was lost");

    auto malformed = std::make_shared<rhi::BufferState>();
    rhi::initialize_resource(*malformed, {runes::type_of<float>(), 4, 1}, device.implementation());
    auto previous = require(Access::make_use(malformed, runes::type_of<float>(), runes::ResourceAccess::read));
    malformed->element_size = 8;
    check(!Access::make_use(malformed, runes::type_of<float>(), runes::ResourceAccess::read),
          "element extent mismatch accepted");
    check(!Access::normalize_uses(device.id(), std::array{previous}), "retained use was not revalidated");
    malformed->element_size = 4;
    if constexpr (sizeof(std::size_t) > 4) {
        malformed->count = std::size_t{std::numeric_limits<std::uint32_t>::max()} + 1;
        check(!Access::make_use(malformed, runes::type_of<float>(), runes::ResourceAccess::read),
              "u32 count overflow accepted");
    }
    malformed->count = 1;
    malformed->device_id = other.id();
    check(!Access::make_use(malformed, runes::type_of<float>(), runes::ResourceAccess::read),
          "owner identity mismatch accepted");
}

void producer_contracts() {
    check(!interop::ProducerStatus{}.complete(), "empty status completed");
    auto producer = require(interop::ProducerStatus::create());
    auto copied = producer;
    auto completion = Access::completion(producer);
    std::atomic<unsigned> calls{};
    completion->on_complete([&](auto status) { check(bool(status), "success changed to error"); ++calls; });
    check(!completion->ready() && calls == 0, "pending status published early");
    require(copied.complete());
    check(completion->ready() && completion->wait() && calls == 1, "success callback missing");
    check(!producer.complete(std::unexpected(failure())), "duplicate changed terminal status");
    check(bool(completion->wait()), "duplicate failure overwrote success");

    auto failed = require(interop::ProducerStatus::create());
    auto fc = Access::completion(failed);
    require(failed.complete(std::unexpected(failure())));
    check(fc->ready() && !fc->wait() && fc->wait().error().message == "controlled external failure",
          "terminal failure lost");
    check(!failed.complete(), "duplicate success accepted after failure");

    auto race = require(interop::ProducerStatus::create());
    std::barrier start{8};
    std::atomic<unsigned> accepted{}, rejected{};
    std::array<std::thread, 8> workers;
    for (auto& worker : workers) worker = std::thread([&, status = race] {
        start.arrive_and_wait();
        auto result = status.complete();
        if (result) ++accepted;
        else if (result.error().code == ErrorCode::invalid_control_flow) ++rejected;
    });
    for (auto& worker : workers) worker.join();
    check(accepted == 1 && rejected == 7 && Access::completion(race)->ready(),
          "concurrent producer completion was not single-assignment");
}

void acquire_contracts() {
    auto impl = std::make_shared<CaptureDevice>(); Device device{impl};
    auto first = require(interop::ProducerStatus::create());
    auto second = require(interop::ProducerStatus::create());
    auto a = point(device.id(), first), b = point(device.id(), second);
    check(a->native_handle == b->native_handle && a->native_value == b->native_value,
          "same-point test fixture differs");
    std::array<std::shared_ptr<rhi::Completion>, 3> waits{a, a, b};
    CommandEncoder encoder;
    auto bad = marker(device.id()); bad->reject = true;
    check(!Access::publish_acquire(encoder, device.id(), bad, waits) && encoder.empty() &&
          encoder.dependency_count() == 0, "failed marker partially recorded acquire");
    auto allocation_failure = marker(device.id()); allocation_failure->fail_usage_allocation = true;
    CommandEncoder failing;
    require(Access::publish_acquire(failing, device.id(), allocation_failure, waits));
    check(!device.submit(std::move(failing)) && impl->capture->enqueues == 0,
          "resource derivation failure reached the native queue");
    check(!Access::publish_acquire(encoder, device.id(), marker(device.id()), {}), "empty signal set accepted");
    auto foreign = std::make_shared<rhi::Completion>();
    foreign->device_id = device.id() + 1;
    std::array<std::shared_ptr<rhi::Completion>, 1> wrong{foreign};
    check(!Access::publish_acquire(encoder, device.id(), marker(device.id()), wrong) && encoder.empty(),
          "wrong device signal mutated encoder");
    auto good = marker(device.id()); good->signals = {a, b};
    CommandEncoder profiling;
    require(profiling.begin_interval("work"));
    check(!Access::publish_acquire(profiling, device.id(), good, waits),
          "acquire discarded an open profiling interval");
    require(profiling.append_extension(marker(device.id())));
    require(profiling.end_interval());
    require(Access::publish_acquire(encoder, device.id(), good, waits));
    check(!encoder.empty() && encoder.dependency_count() == 0, "wait-only marker not retained");
    check(!Access::publish_acquire(encoder, device.id(), good, waits), "second acquire accepted");
    auto submission = require(device.submit(std::move(encoder)));
    check(impl->capture->list.commands.size() == 1 && impl->capture->list.waits.size() == 2,
          "distinct same-point statuses merged or duplicate identity retained");
    check(!Access::can_acquire(encoder), "moved-from encoder remained recordable");
    require(first.complete());
    check(!submission.ready(), "one native point discarded second terminal dependency");
    require(second.complete(std::unexpected(failure())));
    check(submission.ready() && !submission.wait(), "second same-point error was lost");
    impl->capture->list = {};

    CommandEncoder already_recorded; require(already_recorded.append_extension(marker(device.id())));
    check(!Access::publish_acquire(already_recorded, device.id(), good, waits), "nonempty encoder acquired");
    CommandEncoder ready_failure;
    check(!Access::publish_acquire(ready_failure, device.id(), good, waits) && ready_failure.empty(),
          "ready failed signal accepted");
    // A failure between recording and submission is rejected by the marker's
    // second validation, without enqueueing native work.
    auto later = require(interop::ProducerStatus::create()); auto later_point = point(device.id(), later);
    auto guarded = marker(device.id()); guarded->signals = {later_point};
    CommandEncoder delayed;
    std::array<std::shared_ptr<rhi::Completion>, 1> later_wait{later_point};
    require(Access::publish_acquire(delayed, device.id(), guarded, later_wait));
    require(later.complete(std::unexpected(failure())));
    const auto before = impl->capture->enqueues;
    check(!device.submit(std::move(delayed)) && impl->capture->enqueues == before,
          "known failure reached backend enqueue");
}

void predecessor_retention() {
    auto p = require(interop::ProducerStatus::create());
    auto external = require(interop::ProducerStatus::create());
    auto a = point(7, p);
    std::array<std::shared_ptr<rhi::Completion>, 1> predecessor{a};
    auto b = point(7, external, predecessor);
    auto final = std::make_shared<rhi::Completion>();
    final->device_id = 7;
    final->dependencies = {b}; final->finish();
    std::weak_ptr<rhi::Completion> retained = a;
    predecessor = {}; a.reset(); b.reset();
    require(external.complete());
    check(!final->ready() && !retained.expired(), "external success bypassed pending predecessor");
    require(p.complete(std::unexpected(failure())));
    check(final->ready() && !final->wait(), "transitive producer failure was erased");
    final.reset();
    check(retained.expired(), "completed dependency chain retained itself indefinitely");
}
}

int main() {
    try {
        buffer_contracts(); producer_contracts(); acquire_contracts(); predecessor_retention();
        std::cout << "native interop common contracts passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n'; return 1;
    }
}
