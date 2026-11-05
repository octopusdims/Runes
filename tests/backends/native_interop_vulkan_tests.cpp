#include "native_interop_vulkan_helpers.hpp"
#include <runes/compute.hpp>
#include <runes/dsl.hpp>
#include <runes/backends/vulkan.hpp>
#include <charconv>
#include <cstdlib>

using namespace runes;
using namespace runes::dsl;
namespace nt = native_interop_test;
namespace vi = runes::vulkan::interop;
using nt::check;
using nt::take;

namespace {
void instance_dispatch(const Device& device) {
    const vi::NativeDeviceLease empty;
    check(!empty.instance() && !empty.get_instance_proc_addr(),"empty instance inspection returned handles");
    auto lease=take(vi::native_device(take(vi::open(device))));
    check(lease.instance()!=VK_NULL_HANDLE && lease.get_instance_proc_addr(),"instance lease has no dispatch entry point");
    auto query=reinterpret_cast<PFN_vkGetPhysicalDeviceProperties>(lease.get_instance_proc_addr()(lease.instance(),"vkGetPhysicalDeviceProperties"));
    check(query!=nullptr,"instance lease cannot resolve physical-device queries");
    VkPhysicalDeviceProperties properties{};query(lease.physical_device(),&properties);
    check(properties.apiVersion>=VK_API_VERSION_1_3,"leased instance resolved a wrong physical device");
}
template<class T> constexpr T initial() {
    if constexpr (std::same_as<T, float>) return .25f;
    else return 0x80000003u;
}
template<class T> std::shared_ptr<nt::Pipeline> native_pipeline(const std::shared_ptr<nt::Api> &api,
    const vi::BufferLease<T> &lease, bool initialize) {
    return nt::Pipeline::create(api, lease.buffer(), lease.byte_extent(),
        std::make_shared<vi::BufferLease<T>>(lease), std::same_as<T, float>, initialize);
}
template<class T> void inside_list(Device &device,VkBufferUsageFlags usage=nt::Buffer::usage) {
    constexpr std::uint32_t count = 17;
    auto context = take(vi::open(device));
    auto api = std::make_shared<nt::Api>(take(vi::native_device(context)));
    auto external = nt::Buffer::create(api, count,usage);
    auto buffer = take(vi::import_buffer(context, external->descriptor<T>(count, external)));
    auto lease = take(vi::export_buffer(context, buffer));
    auto init = native_pipeline(api, lease, true);
    auto update = native_pipeline(api, lease, false);
    std::weak_ptr<runes::detail::BufferState> weak = buffer.state();
    CommandEncoder encoder;
    // Duplicate declarations must be merged into one canonical read/write use.
    take(vi::record_compute(context, encoder,
                            std::array{take(interop::use(buffer, runes::ResourceAccess::write)),
                                       take(interop::use(buffer, runes::ResourceAccess::read))},
                            [init](const vi::ComputeContext &native) {
                                init->template encode<T>(native.command_buffer, count, T{1}, initial<T>());
                                return std::expected<void, Error>{};
                            }));
    auto transform = take(device.compile(Kernel1D{[](BufferReadWrite<T> values) {
        auto i = dispatch_id().x; values.write(i, values.read(i) * T{2} + T{1});
    }}));
    take(encoder.dispatch(transform(buffer), count));
    auto snapshot = device.create_buffer<T>(count);
    auto read = take(device.compile(Kernel1D{[](BufferRead<T> source, BufferWrite<T> target) {
        auto i = dispatch_id().x; target.write(i, source.read(i));
    }}));
    take(encoder.dispatch(read(buffer, snapshot), count));
    take(vi::record_compute(context, encoder, std::array{take(interop::use(buffer, runes::ResourceAccess::read_write))},
                            [update](const vi::ComputeContext &native) {
                                update->template encode<T>(native.command_buffer, count, T{3}, T{2});
                                return std::expected<void, Error>{};
                            }));
    auto result = take(encoder.download(buffer));
    auto saved = take(encoder.download(snapshot));
    check(encoder.dependency_count() == 6, "native buffer hazards or duplicate-use merging changed");
    buffer = {}; lease = {}; external.reset(); api.reset(); context = {}; init.reset(); update.reset();
    check(!weak.expired(), "recorded native commands failed to retain source buffer");
    auto submitted = take(device.submit(std::move(encoder)));
    take(submitted.wait());
    const auto actual = take(result.wait());
    const auto before = take(saved.wait());
    for (std::uint32_t i = 0; i < count; ++i) {
        const T expected = ((T(i) + initial<T>()) * T{2} + T{1}) * T{3} + T{2};
        check(actual[i] == expected, "inside-list native/Runes/native result mismatch");
        check(before[i] == (T(i) + initial<T>()) * T{2} + T{1}, "native WAR ordering destroyed an earlier read");
    }
    check(weak.expired(), "completed native commands retained input storage indefinitely");
}

template<class T> void external_chain(Device &device, bool failure) {
    constexpr std::uint32_t count = 19;
    auto context = take(vi::open(device));
    auto api = std::make_shared<nt::Api>(take(vi::native_device(context)));
    auto external = nt::Buffer::create(api, count);
    auto destroyed = std::make_shared<std::atomic<unsigned>>(0); external->destroyed = destroyed;
    auto buffer = take(vi::import_buffer(context, external->descriptor<T>(count, external)));
    auto lease = take(vi::export_buffer(context, buffer));
    auto initialize = native_pipeline(api, lease, true);
    auto modify = native_pipeline(api, lease, false);
    auto timeline = nt::Timeline::create(api);
    auto gate = std::make_shared<std::atomic<bool>>(false);
    auto producer = nt::submit_native(context, initialize, timeline, 1, {}, count, T{1}, initial<T>(), failure, gate);
    auto producer_signal = nt::import_job(context, *producer, 1);
    auto uses = std::array{take(interop::use(buffer, runes::ResourceAccess::read_write))};
    auto transform = take(device.compile(Kernel1D{[](BufferReadWrite<T> values) {
        auto i = dispatch_id().x; values.write(i, values.read(i) * T{2} + T{1});
    }}));
    auto stream_a = take(device.create_stream()), stream_b = take(device.create_stream());
    CommandEncoder first;
    const std::array producer_signals{producer_signal};
    take(vi::acquire(context, first, uses, producer_signals));
    take(first.dispatch(transform(buffer), count));
    auto first_submission = take(stream_a.submit(std::move(first)));
    auto runes_signal = take(vi::export_signal(context, first_submission));
    const std::array predecessors{runes_signal};
    // This is an actual external command pool/command buffer and VkQueueSubmit2,
    // not a callback inserted into the Runes command buffer.
    auto consumer = nt::submit_native(context, modify, timeline, 2, predecessors, count, T{3}, T{2});
    auto consumer_signal = nt::import_job(context, *consumer, 2);
    CommandEncoder last;
    const std::array consumer_signals{consumer_signal};
    take(vi::acquire(context, last, uses, consumer_signals));
    auto final_transform = take(device.compile(Kernel1D{[](BufferReadWrite<T> values) {
        auto i = dispatch_id().x; values.write(i, values.read(i) + T{4});
    }}));
    take(last.dispatch(final_transform(buffer), count));
    auto result = take(last.download(buffer));
    auto final_submission = take(stream_b.submit(std::move(last)));
    check(!final_submission.ready(), "completion published before producer terminal status");
    // All four native submissions have now been issued without a caller wait.
    // Even a successful external consumer must retain the failed Runes ancestor.
    uses = {}; buffer = {}; lease = {}; external.reset(); initialize.reset(); modify.reset(); api.reset(); context = {};
    check(destroyed->load() == 0, "external allocation died while native jobs were pending");
    gate->store(true); gate->notify_all();
    const auto completed = final_submission.wait(); // The single caller retirement wait.
    if (failure) {
        check(!completed && completed.error().message == "controlled external producer failure",
              "native signal chain discarded a failed producer/Runes predecessor");
        check(!result.wait(), "failed native chain exposed readback as successful");
    } else {
        take(completed);
        const auto actual = take(result.wait()); // Already-complete readback copy.
        for (std::uint32_t i = 0; i < count; ++i) {
            const T expected = ((T(i) + initial<T>()) * T{2} + T{1}) * T{3} + T{2} + T{4};
            check(actual[i] == expected, "external producer/Runes/consumer/Runes result mismatch");
        }
    }
    consumer.reset(); producer.reset();
    check(destroyed->load() == 1, "native handoff owners leaked or destroyed one allocation more than once");
    check(!producer_signal.on_complete({}), "empty signal callback accepted");
}

void contracts(Device &device, const vulkan::DeviceOptions &options) {
    auto context = take(vi::open(device));
    auto api = std::make_shared<nt::Api>(take(vi::native_device(context)));
    auto external = nt::Buffer::create(api, 7);
    auto desc = external->descriptor<std::uint32_t>(7, external);
    auto first = take(vi::import_buffer(context, desc));
    context = {}; context = take(vi::open(device));
    auto duplicate = take(vi::import_buffer(context, desc));
    check(first.state() == duplicate.state(), "reopened context lost canonical imported buffer identity");
    auto lease = take(vi::export_buffer(context, first));
    check(lease.buffer() == external->handle && lease.byte_extent() == external->extent && lease.count() == 7,
          "export copied/replaced or changed native storage");
    check(take(vi::reimport_buffer(context, lease)).state() == first.state(), "reimport did not retain original buffer state");
    check(take(vi::import_buffer(context, desc)).state() == first.state(), "export changed imported buffer identity policy");
    auto bad = desc; --bad.count; check(!vi::import_buffer(context, bad), "conflicting import count accepted");
    auto compute_only=nt::Buffer::create(api,7,nt::Buffer::usage & ~VK_BUFFER_USAGE_INDEX_BUFFER_BIT);
    check(!vi::import_buffer(context,compute_only->descriptor<std::uint32_t>(7,compute_only)),"u32 import without index usage accepted");
    bad = desc; bad.allocation_owner = std::make_shared<int>(1); check(!vi::import_buffer(context, bad), "conflicting owner accepted");
    bad = desc; bad.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT; check(!vi::import_buffer(context, bad), "missing native usage accepted");
    bad = desc; bad.flags = VK_BUFFER_CREATE_SPARSE_BINDING_BIT; check(!vi::import_buffer(context, bad), "sparse native buffer accepted");
    bad = desc; bad.current_family = VK_QUEUE_FAMILY_IGNORED; check(!vi::import_buffer(context, bad), "foreign queue family accepted");
    bad = desc; bad.byte_extent = 3; check(!vi::import_buffer(context, bad), "short native buffer accepted");
    bad = desc; bad.buffer = VK_NULL_HANDLE; check(!vi::import_buffer(context, bad), "null native buffer accepted");
    bad = desc; bad.count = std::size_t(std::numeric_limits<std::uint32_t>::max()) + 1;
    check(!vi::import_buffer(context, bad), "u32 native buffer size overflow accepted");
    check(!vi::import_buffer(context, external->descriptor<float>(7, external)), "one native handle imported with two element types");
    auto empty_external = nt::Buffer::create(api, 0);
    auto empty = take(vi::import_buffer(context, empty_external->descriptor<float>(0, empty_external)));
    check(empty.size() == 0 && empty.state(), "empty logical native buffer rejected");
    auto owned = device.create_buffer<float>(3);
    auto owned_lease = take(vi::export_buffer(context, owned));
    vi::BufferImport<float> owned_desc{.device = api->lease, .buffer = owned_lease.buffer(), .count = 3,
        .byte_extent = owned_lease.byte_extent(), .usage = nt::Buffer::usage,
        .current_family = api->lease.queue_family(), .allocation_owner = std::make_shared<vi::BufferLease<float>>(owned_lease)};
    check(!vi::import_buffer(context, owned_desc), "raw import of exported Runes allocation accepted");
    auto other = take(vulkan::create_device(options));
    auto other_context = take(vi::open(other));
    bad = desc; bad.device = take(vi::native_device(other_context));
    check(!vi::import_buffer(context, bad) && !vi::reimport_buffer(other_context, lease), "foreign VkDevice token accepted");
    check(!vi::open(Device{}) && !vi::native_device(vi::Context{}), "empty native context accepted");
    check(!interop::use(first, static_cast<runes::ResourceAccess>(255)), "unknown buffer access accepted");

    auto timeline = nt::Timeline::create(api);
    auto status = take(interop::ProducerStatus::create());
    take(status.complete(std::unexpected(Error{.code = ErrorCode::execution_failed, .message = "known failed producer"})));
    check(!status.complete(), "ProducerStatus accepted a second completion");
    auto failed_signal = take(vi::import_signal(context, {.device = api->lease, .semaphore = timeline->handle,
        .value = 1, .terminal_status = status, .external_owner = timeline}));
    const std::array uses{take(interop::use(first, runes::ResourceAccess::read_write))};
    const std::array signals{failed_signal};
    CommandEncoder encoder;
    check(!vi::acquire(context, encoder, uses, signals), "ready failed acquire accepted");
    check(encoder.empty() && encoder.dependency_count() == 0, "failed acquire modified empty encoder");
    check(!vi::acquire(context, encoder, uses, {}), "acquire without a native point accepted");
    check(!vi::record_compute(context, encoder, uses, {}), "empty native compute callback accepted");
    check(encoder.empty(), "invalid callback mutated encoder");
    check(!vi::export_signal(context, Submission{}), "empty submission exported");
    vi::SignalImport invalid{.device = api->lease, .semaphore = timeline->handle, .value = 0,
        .terminal_status = status, .external_owner = timeline};
    check(!vi::import_signal(context, invalid), "zero timeline value accepted");
    invalid.value = 1; invalid.device = take(vi::native_device(other_context));
    check(!vi::import_signal(context, invalid), "foreign timeline device token accepted");
}

void failures_and_reentry(Device &device) {
    auto context = take(vi::open(device));
    auto api = std::make_shared<nt::Api>(take(vi::native_device(context)));
    auto buffer = device.create_buffer<std::uint32_t>(5); // Existing zero initialization is the sentinel.
    auto lease = take(vi::export_buffer(context, buffer));
    auto initialize = native_pipeline(api, lease, true);
    const std::array uses{take(interop::use(buffer, runes::ResourceAccess::read_write))};
    CommandEncoder encoder;
    take(vi::record_compute(context, encoder, uses, [initialize](const vi::ComputeContext &native) {
        initialize->encode(native.command_buffer, 5, 1u, 99u); return std::expected<void, Error>{};
    }));
    take(vi::record_compute(context, encoder, uses, [](const vi::ComputeContext &) -> std::expected<void, Error> {
        throw std::runtime_error("controlled native callback exception");
    }));
    check(!device.submit(std::move(encoder)), "throwing native callback submitted partial work");
    for (auto value : take(buffer.download())) check(value == 0, "failed native recording changed GPU bytes");
    take(vi::with_native_queue(context, [&](const vi::QueueContext &queue) {
        check(!vi::with_native_queue(context, [](const auto &) { return VK_SUCCESS; }), "recursive native queue callback accepted");
        CommandEncoder nested;
        const std::array<std::uint32_t, 1> data{123}; take(nested.upload(buffer, std::span{data}));
        auto submitted = device.submit(std::move(nested));
        check(!submitted && submitted.error().code == ErrorCode::invalid_control_flow, "native queue callback reentered ordinary Runes submit");
        return api->QueueSubmit2(queue.queue, 0, nullptr, VK_NULL_HANDLE);
    }));
    CommandEncoder successful;
    take(vi::record_compute(context, successful, uses, [context](const vi::ComputeContext &) {
        check(!vi::with_native_queue(context, [](const auto &) { return VK_SUCCESS; }), "compute callback reentered native queue");
        return std::expected<void, Error>{};
    }));
    auto submitted = take(device.submit(std::move(successful)));
    // The guard is scoped to native recording/submission, never host completion
    // callbacks. Reenter by submitting, but do not wait on this callback thread.
    auto promise = std::make_shared<std::promise<std::expected<Submission, Error>>>();
    auto future = promise->get_future();
    take(submitted.on_complete([device, buffer, promise](const auto &status) mutable {
        if (!status) { promise->set_value(std::unexpected(status.error())); return; }
        CommandEncoder followup;
        const std::array<std::uint32_t, 1> data{321};
        if (auto encoded = followup.upload(buffer, std::span{data}); !encoded) {
            promise->set_value(std::unexpected(encoded.error())); return;
        }
        promise->set_value(device.submit(std::move(followup)));
    }));
    take(take(future.get()).wait());
    check(take(buffer.download()).front() == 321, "ordinary completion callback could not reenter Runes");
}

void independent_reverse_chains(Device &device) {
    constexpr std::uint32_t count = 11;
    auto context = take(vi::open(device));
    auto api = std::make_shared<nt::Api>(take(vi::native_device(context)));
    auto gate = std::make_shared<std::atomic<bool>>(false);
    auto transform = take(device.compile(Kernel1D{[](BufferReadWrite<std::uint32_t> values) {
        auto i = dispatch_id().x; values.write(i, values.read(i) + 7u);
    }}));
    auto final_transform = take(device.compile(Kernel1D{[](BufferReadWrite<std::uint32_t> values) {
        auto i = dispatch_id().x; values.write(i, values.read(i) + 11u);
    }}));
    struct Chain {
        runes::Buffer<std::uint32_t> buffer;
        std::shared_ptr<nt::Timeline> timeline;
        std::shared_ptr<nt::Pipeline> modify;
        std::unique_ptr<nt::Pending> producer, consumer;
        std::shared_ptr<std::atomic<unsigned>> destroyed;
        Stream first_stream, last_stream;
        CommandEncoder first, last;
        Readback<std::uint32_t> result;
        Submission final_submission;
    };
    std::array<Chain, 2> chains;
    for (std::uint32_t i = 0; i < chains.size(); ++i) {
        auto &chain = chains[i];
        auto external = nt::Buffer::create(api, count);
        chain.destroyed = std::make_shared<std::atomic<unsigned>>(0); external->destroyed = chain.destroyed;
        chain.buffer = take(vi::import_buffer(context, external->descriptor<std::uint32_t>(count, external)));
        auto lease = take(vi::export_buffer(context, chain.buffer));
        chain.modify = native_pipeline(api, lease, false);
        chain.timeline = nt::Timeline::create(api);
        chain.producer = nt::submit_native(context, native_pipeline(api, lease, true), chain.timeline, 1,
            {}, count, 1u, 100u + i * 1000u, false, gate);
        const auto point = nt::import_job(context, *chain.producer, 1);
        take(vi::acquire(context, chain.first,
                         std::array{take(interop::use(chain.buffer, runes::ResourceAccess::read_write))},
                         std::array{point}));
        take(chain.first.dispatch(transform(chain.buffer), count));
        chain.first_stream = take(device.create_stream()); chain.last_stream = take(device.create_stream());
    }
    // Both independent producers/encodings are retained; reverse their first
    // Runes submissions, then reverse that order again for final consumers.
    for (unsigned index : {1u, 0u}) {
        auto &chain = chains[index];
        const auto first = take(chain.first_stream.submit(std::move(chain.first)));
        const auto point = take(vi::export_signal(context, first));
        chain.consumer = nt::submit_native(context, chain.modify, chain.timeline, 2,
            std::array{point}, count, 3u, 2u);
        const auto output = nt::import_job(context, *chain.consumer, 2);
        take(vi::acquire(context, chain.last,
                         std::array{take(interop::use(chain.buffer, runes::ResourceAccess::read_write))},
                         std::array{output}));
        take(chain.last.dispatch(final_transform(chain.buffer), count));
        chain.result = take(chain.last.download(chain.buffer));
        chain.buffer = {}; chain.modify.reset();
    }
    context = {}; api.reset();
    for (auto &chain : chains) chain.final_submission = take(chain.last_stream.submit(std::move(chain.last)));
    for (const auto &chain : chains) check(!chain.final_submission.ready(), "independent chain lost its pending terminal status");
    gate->store(true); gate->notify_all();
    for (std::uint32_t index = 0; index < chains.size(); ++index) {
        auto &chain = chains[index]; take(chain.final_submission.wait());
        const auto actual = take(chain.result.wait());
        for (std::uint32_t i = 0; i < count; ++i)
            check(actual[i] == (100u + index * 1000u + i + 7u) * 3u + 2u + 11u,
                  "reverse-submitted native chains shared or corrupted resources");
        chain.consumer.reset(); chain.producer.reset();
        check(chain.destroyed->load() == 1, "independent native chain leaked its allocation");
    }
}

void registry_custom_deleter(const vulkan::DeviceOptions &options) {
    std::weak_ptr<runes::detail::DeviceImpl> weak_device;
    auto deletions = std::make_shared<std::atomic<unsigned>>(0);
    {
        auto device = take(vulkan::create_device(options)); weak_device = device.implementation();
        auto context = take(vi::open(device));
        auto api = std::make_shared<nt::Api>(take(vi::native_device(context)));
        auto external = nt::Buffer::create(api, 3);
        auto owner = std::shared_ptr<void>(new int{1}, [context, external, deletions](void *pointer) {
            delete static_cast<int *>(pointer); ++*deletions;
        });
        auto descriptor = external->descriptor<std::uint32_t>(3, external);
        descriptor.allocation_owner = owner;
        auto buffer = take(vi::import_buffer(context, descriptor));
        check(take(vi::import_buffer(context, descriptor)).state() == buffer.state(), "custom owner broke canonical identity");
    }
    check(deletions->load() == 1 && weak_device.expired(),
          "registry retained a custom deleter's Context/Device through an allocator weak control block");
}
} // namespace

int main(int argc, char **argv) {
    try {
        if (argc > 1 && std::string_view{argv[1]} != "--vulkan") throw std::runtime_error("expected --vulkan");
        vulkan::DeviceOptions options{.validation = std::getenv("RUNES_VULKAN_VALIDATION") != nullptr};
        if (const auto *selected = std::getenv("RUNES_VULKAN_DEVICE")) {
            const std::string_view text{selected};
            std::uint32_t index{};
            const auto parsed = std::from_chars(text.data(), text.data() + text.size(), index);
            if (parsed.ec != std::errc{} || parsed.ptr != text.data() + text.size()) throw std::runtime_error("invalid RUNES_VULKAN_DEVICE");
            options.device_index = index;
        }
        auto created = vulkan::create_device(options);
        if (!created) { std::cerr << created.error().describe() << '\n'; return created.error().code == ErrorCode::backend_unavailable ? 77 : 1; }
        auto device = std::move(*created);
        instance_dispatch(device);
        contracts(device, options);
        inside_list<float>(device); inside_list<std::uint32_t>(device);
        inside_list<float>(device,nt::Buffer::usage & ~VK_BUFFER_USAGE_INDEX_BUFFER_BIT);
        external_chain<float>(device, false); external_chain<std::uint32_t>(device, false);
        external_chain<std::uint32_t>(device, true);
        failures_and_reentry(device);
        independent_reverse_chains(device);
        registry_custom_deleter(options);
        std::cout << "Vulkan native interop: f32/u32 external producer -> Runes -> external consumer -> Runes; aliases, lifetime, hazards and failure chains passed\n";
        return 0;
    } catch (const std::exception &exception) { std::cerr << exception.what() << '\n'; return 1; }
}
