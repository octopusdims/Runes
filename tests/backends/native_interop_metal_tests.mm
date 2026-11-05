#include <runes/interop/metal.hpp>
#include <runes/backends/metal.hpp>
#include <runes/backends/interpreter.hpp>
#include <runes/compute.hpp>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <array>
#include <atomic>
#include <bit>
#include <future>
#include <iostream>
#include <limits>
#include <mutex>
#include <optional>
#include <stdexcept>

namespace {
using namespace runes;
namespace interop = runes::metal::interop;
constexpr std::uint32_t count = 17;
void check(bool value, const char* message) { if (!value) throw std::runtime_error{message}; }
template<class T> T require(std::expected<T, Error> value) {
    if (!value) throw std::runtime_error{value.error().describe()};
    return std::move(*value);
}
void require(std::expected<void, Error> value) {
    if (!value) throw std::runtime_error{value.error().describe()};
}
auto failed(const char* message) {
    return std::unexpected(Error{.code = ErrorCode::execution_failed, .message = message});
}

struct NativeKernels {
    interop::NativeDeviceLease lease;
    __strong id<MTLDevice> device;
    __strong id<MTLLibrary> library;
    __strong id<MTLComputePipelineState> producer, consumer;
    __strong id<MTLCommandQueue> external_queue;
    std::atomic_uint callback_errors{};

    explicit NativeKernels(const interop::Context& context) : lease{require(interop::native_device(context))} {
        device = (__bridge id<MTLDevice>)lease.device();
        external_queue = [device newCommandQueue];
        check(external_queue != nil, "external Metal queue creation failed");
        static const char* source = R"MSL(
#include <metal_stdlib>
using namespace metal;
kernel void produce(device uint* u [[buffer(0)]], device float* f [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    if (i < 17u) { u[i] = 0xf1230000u ^ (i * 0x10001u); f[i] = float(i) * 0.25f - 2.0f; }
}
kernel void consume(device uint* u [[buffer(0)]], device float* f [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    if (i < 17u) { u[i] = (u[i] ^ 0xa5a5a5a5u) + 7u; f[i] = f[i] * 0.5f + 1.0f; }
}
)MSL";
        auto options = [[MTLCompileOptions alloc] init];
        options.languageVersion = MTLLanguageVersion2_3;
        NSError* error = nil;
        library = [device newLibraryWithSource:[NSString stringWithUTF8String:source] options:options error:&error];
        if (!library) throw std::runtime_error{error.localizedDescription.UTF8String ?: "native Metal library failed"};
        producer = [device newComputePipelineStateWithFunction:[library newFunctionWithName:@"produce"] error:&error];
        consumer = [device newComputePipelineStateWithFunction:[library newFunctionWithName:@"consume"] error:&error];
        check(producer && consumer, "native Metal pipeline creation failed");
    }
};

void dispatch_native(id<MTLComputeCommandEncoder> encoder, id<MTLComputePipelineState> pipeline,
                     id<MTLBuffer> u, id<MTLBuffer> f) {
    [encoder setComputePipelineState:pipeline];
    [encoder setBuffer:u offset:0 atIndex:0];
    [encoder setBuffer:f offset:0 atIndex:1];
    [encoder dispatchThreads:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(8, 1, 1)];
}

// Delays publication, never GPU retirement or its handler. It guarantees a
// producer's failure becomes known only after both downstream submissions exist.
struct TerminalGate {
    runes::interop::ProducerStatus status{require(runes::interop::ProducerStatus::create())};
    std::mutex mutex;
    bool released{}, retired{}, published{}, logical_failure{};
    std::expected<void, Error> result;
    std::shared_ptr<NativeKernels> native;

    void publish_if_ready() {
        std::optional<std::expected<void, Error>> value;
        {
            const std::lock_guard lock{mutex};
            if (released && retired && !published) { published = true; value = result; }
        }
        if (value && !status.complete(std::move(*value))) ++native->callback_errors;
    }
    void retire(std::expected<void, Error> value) {
        {
            const std::lock_guard lock{mutex};
            retired = true;
            result = value ? (logical_failure ? std::expected<void, Error>{failed("controlled external producer failure")}
                                             : std::expected<void, Error>{}) : std::move(value);
        }
        publish_if_ready();
    }
    void release() { { const std::lock_guard lock{mutex}; released = true; } publish_if_ready(); }
};

struct ExternalOwner {
    std::shared_ptr<NativeKernels> native;
    interop::BufferLease<std::uint32_t> u;
    interop::BufferLease<float> f;
    interop::SignalLease predecessor;
    __strong id<MTLSharedEvent> event;
};

void commit_external(id<MTLCommandBuffer> commands, const std::shared_ptr<ExternalOwner>& owner,
                     const std::shared_ptr<TerminalGate>& terminal, std::uint64_t point) {
    // Every allocation/capture is prepared before commit. The completed handler
    // retains external resources and reports status only after physical retirement.
    // Blocks preserve C++ reference captures as references: explicitly copy the
    // shared owners so this block cannot outlive its reference-typed parameters.
    const auto retained_owner = owner;
    const auto retained_terminal = terminal;
    [commands addCompletedHandler:^(id<MTLCommandBuffer> finished) {
        @autoreleasepool {
            std::expected<void, Error> result;
            if (finished.status == MTLCommandBufferStatusError) {
                result = failed("external Metal command buffer failed");
                // Work has retired. This only prevents an error from stranding
                // a downstream wait; the separate terminal status remains failed.
                if (retained_owner->event.signaledValue < point) retained_owner->event.signaledValue = point;
            }
            retained_terminal->retire(std::move(result));
        }
    }];
    [commands commit];
}

auto stage_one(const Device& device) {
    Kernel1D kernel = [](BufferReadWrite<std::uint32_t> u, BufferReadWrite<float> f) {
        const auto i = dispatch_id().x;
        u.write(i, u.read(i) + 0x00100001u);
        f.write(i, f.read(i) * 2.f - .5f);
    };
    return require(device.compile(kernel, {.fast_math = false}));
}
auto stage_two(const Device& device) {
    Kernel1D kernel = [](BufferReadWrite<std::uint32_t> u, BufferReadWrite<float> f) {
        const auto i = dispatch_id().x;
        u.write(i, u.read(i) ^ 0xff00ff00u);
        f.write(i, f.read(i) + 3.75f);
    };
    return require(device.compile(kernel, {.fast_math = false}));
}

struct PendingChain {
    CommandEncoder commands;
    Readback<std::uint32_t> u;
    Readback<float> f;
    std::shared_ptr<TerminalGate> producer;
    std::shared_ptr<NativeKernels> native;
    bool expect_failure{};
};

PendingChain prepare_chain(const Device& device, bool logical_failure) {
    auto context = require(interop::open(device));
    auto native = std::make_shared<NativeKernels>(context);
    auto raw_u = [native->device newBufferWithLength:count * 4 options:MTLResourceStorageModePrivate];
    auto raw_f = [native->device newBufferWithLength:count * 4 options:MTLResourceStorageModePrivate];
    check(raw_u && raw_f, "external private buffers failed");
    auto u = require(interop::import_buffer<std::uint32_t>(context,
        {.device = native->lease, .buffer = (__bridge void*)raw_u, .count = count, .allocation_owner = native}));
    auto f = require(interop::import_buffer<float>(context,
        {.device = native->lease, .buffer = (__bridge void*)raw_f, .count = count, .allocation_owner = native}));
    auto owner = std::make_shared<ExternalOwner>();
    owner->native = native;
    owner->u = require(interop::export_buffer(context, u));
    owner->f = require(interop::export_buffer(context, f));
    owner->event = [native->device newSharedEvent];
    check(owner->event != nil, "external shared event failed");
    auto producer_status = std::make_shared<TerminalGate>();
    producer_status->native = native;
    producer_status->logical_failure = logical_failure;
    auto produce = [native->external_queue commandBuffer];
    check(produce != nil, "external producer command buffer failed");
    auto producer_encoder = [produce computeCommandEncoder];
    check(producer_encoder != nil, "external producer compute encoder failed");
    dispatch_native(producer_encoder, native->producer, raw_u, raw_f);
    [producer_encoder endEncoding];
    [produce encodeSignalEvent:owner->event value:1];
    commit_external(produce, owner, producer_status, 1);
    auto incoming = require(interop::import_signal(context,
        {.device = native->lease, .shared_event = (__bridge void*)owner->event, .value = 1,
         .terminal_status = producer_status->status, .external_owner = owner}));
    const std::array uses{require(runes::interop::use(u, runes::ResourceAccess::read_write)),
                          require(runes::interop::use(f, runes::ResourceAccess::read_write))};
    CommandEncoder first;
    require(interop::acquire(context, first, uses, std::array{incoming}));
    auto first_pipeline = stage_one(device);
    require(first.dispatch(first_pipeline(u, f), count, 8));
    auto first_submission = require(device.submit(std::move(first)));
    // Use a separate consumer owner. Mutating the producer's retained owner to
    // hold the successor signal would create owner -> successor -> predecessor
    // completion -> owner, an otherwise permanent retention cycle.
    auto consumer_owner = std::make_shared<ExternalOwner>(*owner);
    consumer_owner->predecessor = require(interop::export_signal(context, first_submission));

    auto consumer_status = std::make_shared<TerminalGate>();
    consumer_status->native = native;
    consumer_status->release();
    auto consume = [native->external_queue commandBuffer];
    check(consume != nil, "external consumer command buffer failed");
    [consume encodeWaitForEvent:(__bridge id<MTLSharedEvent>)consumer_owner->predecessor.shared_event()
                         value:consumer_owner->predecessor.value()];
    auto consumer_encoder = [consume computeCommandEncoder];
    check(consumer_encoder != nil, "external consumer compute encoder failed");
    dispatch_native(consumer_encoder, native->consumer, raw_u, raw_f);
    [consumer_encoder endEncoding];
    [consume encodeSignalEvent:owner->event value:2];
    commit_external(consume, consumer_owner, consumer_status, 2);
    auto returned = require(interop::import_signal(context,
        {.device = native->lease, .shared_event = (__bridge void*)owner->event, .value = 2,
         .terminal_status = consumer_status->status, .external_owner = consumer_owner,
         .predecessors = {consumer_owner->predecessor}}));
    PendingChain pending;
    pending.producer = producer_status;
    pending.native = native;
    pending.expect_failure = logical_failure;
    require(interop::acquire(context, pending.commands, uses, std::array{returned}));
    auto last_pipeline = stage_two(device);
    require(pending.commands.dispatch(last_pipeline(u, f), count, 8));
    pending.u = require(pending.commands.download(u));
    pending.f = require(pending.commands.download(f));
    // Context, source buffers, raw Objective-C locals, first Submission, both
    // SignalLease locals and native pipelines leave scope before final submit.
    return pending;
}

void finish_chain(PendingChain& pending, Submission& final) {
    pending.producer->release();
    const auto status = final.wait(); // The chain's only explicit caller wait.
    if (pending.expect_failure) {
        check(!status && status.error().message.find("controlled external producer failure") != std::string::npos,
              "native signal reachability erased a predecessor's terminal failure");
        check(!pending.u.wait() && !pending.f.wait(), "failed chain exposed a successful readback");
    } else {
        require(status);
        const auto u = require(pending.u.wait());
        const auto f = require(pending.f.wait());
        for (std::uint32_t i = 0; i != count; ++i) {
            const auto expected_u = ((((0xf1230000u ^ (i * 0x10001u)) + 0x00100001u) ^ 0xa5a5a5a5u) + 7u) ^ 0xff00ff00u;
            const float expected_f = (((float(i) * .25f - 2.f) * 2.f - .5f) * .5f + 1.f) + 3.75f;
            check(u[i] == expected_u, "external/Runes bidirectional u32 data mismatch");
            check(std::bit_cast<std::uint32_t>(f[i]) == std::bit_cast<std::uint32_t>(expected_f),
                  "external/Runes bidirectional FP32 data mismatch");
        }
    }
    check(pending.native->callback_errors == 0, "external terminal status callback failed");
}

void bidirectional(const Device& device) {
    auto first = prepare_chain(device, false);
    auto second = prepare_chain(device, false);
    // Independently retained chains, final encoders intentionally submitted in
    // reverse order. No host wait/readback occurred while creating either chain.
    auto second_submission = require(device.submit(std::move(second.commands)));
    auto first_submission = require(device.submit(std::move(first.commands)));
    second.producer->release();
    first.producer->release();
    finish_chain(second, second_submission);
    finish_chain(first, first_submission);
    auto error = prepare_chain(device, true);
    auto error_submission = require(device.submit(std::move(error.commands)));
    finish_chain(error, error_submission);
    std::cout << "external producer -> Runes -> external consumer -> Runes: 2 reversed successful chains + delayed predecessor failure passed\n";
}

void aliases_and_preflight(const Device& device) {
    auto context = require(interop::open(device));
    auto native = require(interop::native_device(context));
    const auto mtl_device = (__bridge id<MTLDevice>)native.device();
    auto raw = [mtl_device newBufferWithLength:count * 4 options:MTLResourceStorageModeShared];
    check(raw != nil, "shared test buffer failed");
    auto allocation = std::make_shared<int>(7);
    interop::BufferImport<float> description{.device = native, .buffer = (__bridge void*)raw,
                                            .count = count, .allocation_owner = allocation};
    auto a = require(interop::import_buffer(context, description));
    auto b = require(interop::import_buffer(context, description));
    check(a.state() == b.state(), "duplicate imports do not share canonical state");
    context = require(interop::open(device));
    auto reopened = require(interop::import_buffer(context, description));
    check(reopened.state() == a.state(), "reopened context lost live canonical state");
    auto lease = require(interop::export_buffer(context, a));
    check(lease.buffer() == (__bridge void*)raw && lease.count() == count && lease.byte_extent() == count * 4 &&
          lease.device_id() == device.id(), "buffer export changed native identity/extent");
    check(require(interop::reimport_buffer(context, lease)).state() == a.state(), "lease reimport changed canonical state");
    auto same_owner = description;
    same_owner.allocation_owner = std::shared_ptr<void>{allocation, static_cast<void*>(allocation.get())};
    check(require(interop::import_buffer(context, same_owner)).state() == a.state(), "owner alias with same control block rejected");
    auto changed = description;
    changed.count = count - 1;
    check(!interop::import_buffer(context, changed), "conflicting count accepted");
    changed = description;
    changed.allocation_owner = std::shared_ptr<void>{allocation.get(), [](void*) {}};
    check(!interop::import_buffer(context, changed), "different owner control block with same address accepted");
    check(!interop::import_buffer<std::uint32_t>(context,
        {.device = native, .buffer = (__bridge void*)raw, .count = count, .allocation_owner = allocation}),
        "same native allocation reinterpreted as another dtype");
    auto owned = device.create_buffer<float>(count);
    const auto owned_lease = require(interop::export_buffer(context, owned));
    check(!interop::import_buffer<float>(context,
        {.device = native, .buffer = owned_lease.buffer(), .count = count}), "raw import of Runes-owned exported buffer accepted");
    check(require(interop::reimport_buffer(context, owned_lease)).state() == owned.state(), "owned reimport changed storage");
    check(!interop::import_buffer<float>(context, {.device = native, .count = count}), "null native buffer accepted");
    check(!interop::import_buffer<float>(context,
        {.device = native, .buffer = (__bridge void*)raw, .count = std::size_t{std::numeric_limits<std::uint32_t>::max()} + 1}),
        "unrepresentable count accepted");
    check(!interop::import_buffer<float>(context,
        {.device = native, .buffer = (__bridge void*)raw, .count = count + 1}), "undersized native buffer accepted");
    auto foreign = require(metal::create_device());
    const auto other = require(interop::open(foreign));
    check(!interop::import_buffer(other, description) && !interop::reimport_buffer(other, lease), "foreign Runes device identity accepted");
    check(!interop::open(interpreter::create_device()), "wrong backend context accepted");
    auto untracked = [mtl_device newBufferWithLength:count * 4 options:MTLResourceStorageModePrivate | MTLResourceHazardTrackingModeUntracked];
    check(untracked != nil, "untracked preflight fixture failed");
    check(!interop::import_buffer<float>(context,
        {.device = native, .buffer = (__bridge void*)untracked, .count = count}), "untracked Metal resource accepted");
    const auto required = [mtl_device heapBufferSizeAndAlignWithLength:count * 4 options:MTLResourceStorageModePrivate];
    auto heap_descriptor = [[MTLHeapDescriptor alloc] init];
    heap_descriptor.storageMode = MTLStorageModePrivate;
    heap_descriptor.hazardTrackingMode = MTLHazardTrackingModeTracked;
    heap_descriptor.size = required.size + required.align;
    auto heap = [mtl_device newHeapWithDescriptor:heap_descriptor];
    auto heap_buffer = [heap newBufferWithLength:count * 4 options:MTLResourceStorageModePrivate];
    check(heap && heap_buffer, "heap preflight fixture failed");
    check(!interop::import_buffer<float>(context,
        {.device = native, .buffer = (__bridge void*)heap_buffer, .count = count}), "heap-backed Metal resource accepted");
    auto empty_raw = [mtl_device newBufferWithLength:1 options:MTLResourceStorageModeShared];
    auto empty = require(interop::import_buffer<float>(context, {.device = native, .buffer = (__bridge void*)empty_raw, .count = 0}));
    check(empty.empty() && require(interop::export_buffer(context, empty)).byte_extent() == 1, "empty logical native buffer changed storage");
    check(!runes::interop::use(a, static_cast<runes::ResourceAccess>(255)), "invalid declared access accepted");
    CommandEncoder untouched;
    check(!interop::record_compute(context, untouched, {}, {}) && untouched.empty(), "empty callback mutated encoder");
    const std::array wrong_use{
        require(runes::interop::use(foreign.create_buffer<float>(1), runes::ResourceAccess::read))};
    check(!interop::record_compute(context, untouched, wrong_use, [](const auto&) -> std::expected<void, Error> { return {}; }) && untouched.empty(),
          "foreign resource mutated encoder");
    check(!interop::acquire(context, untouched, {}, {}) && untouched.empty(), "signal-free acquire accepted");
    std::cout << "canonical aliases, native storage restrictions and unchanged-encoder preflight passed\n";
}

void automatic_heap_import(const Device& device) {
    const auto context=require(interop::open(device));
    const auto token=require(interop::native_device(context));
    const auto native=(__bridge id<MTLDevice>)token.device();
    struct Allocation {
        __strong id<MTLHeap> heap;
        __strong id<MTLBuffer> buffer;
    };
    auto allocation=std::make_shared<Allocation>();
    auto desc=[[MTLHeapDescriptor alloc] init];
    desc.storageMode=MTLStorageModePrivate;
    desc.hazardTrackingMode=MTLHazardTrackingModeTracked;
    desc.type=MTLHeapTypeAutomatic;
    auto required=[native heapBufferSizeAndAlignWithLength:count*4 options:MTLResourceStorageModePrivate|MTLResourceHazardTrackingModeTracked];
    desc.size=required.size+required.align;
    allocation->heap=[native newHeapWithDescriptor:desc];
    allocation->buffer=[allocation->heap newBufferWithLength:count*4 options:MTLResourceStorageModePrivate|MTLResourceHazardTrackingModeTracked];
    check(allocation->heap && allocation->buffer,"automatic heap fixture allocation failed");
    interop::BufferImport<float> import{.device=token,.buffer=(__bridge void*)allocation->buffer,
        .count=count,.allocation_owner=allocation,.heap_policy=interop::HeapImportPolicy::retained_automatic};
    auto input=require(interop::import_buffer<float>(context,import));
    auto alias=require(interop::import_buffer<float>(context,import));
    check(input.state()==alias.state(),"automatic heap import lost canonical aliases");
    auto missing=import;missing.allocation_owner={};
    check(!interop::import_buffer<float>(context,missing),"heap import without allocator owner accepted");
    missing=import;missing.heap_policy=static_cast<interop::HeapImportPolicy>(255);
    check(!interop::import_buffer<float>(context,missing),"invalid heap policy accepted");
    missing=import;missing.allocation_owner=std::make_shared<int>(1);
    check(!interop::import_buffer<float>(context,missing),"heap import with conflicting allocator owner accepted");
    auto lease=require(interop::export_buffer(context,input));
    check(require(interop::reimport_buffer(context,lease)).state()==input.state(),"heap export/reimport changed canonical state");
    const std::array<float,count> values=[] { std::array<float,count> data{};data.fill(2.f);return data; }();
    require(input.upload(values));
    auto output=device.create_buffer<float>(count);
    Kernel1D add=[](BufferRead<float> x,BufferWrite<float> y) { auto i=dispatch_id().x;y.write(i,x.read(i)+1.f); };
    auto pipeline=require(device.compile(add));
    std::weak_ptr<Allocation> lifetime=allocation;
    CommandEncoder commands;require(commands.dispatch(pipeline(input,output),count,1));
    auto readback=require(commands.download(output));
    import.allocation_owner={};missing.allocation_owner={};allocation.reset();input={};alias={};lease={};
    check(!lifetime.expired(),"pending heap command lost its allocator owner");
    require(require(device.submit(std::move(commands))).wait());
    for(auto value:require(readback.wait())) check(value==3.f,"automatic heap GPU execution differed");
    // Aliasing after adoption violates the contract and is diagnosed at a
    // subsequent interop boundary, rather than silently exposing a new alias.
    auto other_heap=[native newHeapWithDescriptor:desc];
    auto raw=[other_heap newBufferWithLength:count*4 options:MTLResourceStorageModePrivate|MTLResourceHazardTrackingModeTracked];
    [raw makeAliasable];
    check(!interop::import_buffer<float>(context,{.device=token,.buffer=(__bridge void*)raw,.count=count,
        .allocation_owner=std::make_shared<int>(1),.heap_policy=interop::HeapImportPolicy::retained_automatic}),
        "aliasable automatic heap accepted");
    desc.type=MTLHeapTypePlacement;
    auto placement=[native newHeapWithDescriptor:desc];
    auto placed=[placement newBufferWithLength:count*4 options:MTLResourceStorageModePrivate|MTLResourceHazardTrackingModeTracked offset:0];
    check(placed!=nil,"placement heap negative fixture failed");
    check(!interop::import_buffer<float>(context,{.device=token,.buffer=(__bridge void*)placed,.count=count,
        .allocation_owner=std::make_shared<int>(1),.heap_policy=interop::HeapImportPolicy::retained_automatic}),
        "placement heap imported through automatic policy");
    std::cout<<"retained automatic heap execution, aliases and explicit policy passed\n";
}

void registry_lifetime() {
    std::weak_ptr<runes::detail::DeviceImpl> weak_device;
    std::weak_ptr<void> weak_owner;
    std::atomic_uint deletions{};
    {
        auto device = require(metal::create_device());
        weak_device = device.implementation();
        auto context = require(interop::open(device));
        auto token = require(interop::native_device(context));
        auto raw = [(__bridge id<MTLDevice>)token.device() newBufferWithLength:4 options:MTLResourceStorageModeShared];
        // A weak_ptr to this allocator control block in the registry would keep
        // its Context-capturing deleter alive and create a device ownership cycle.
        std::shared_ptr<void> owner{new int(1), [context, &deletions](void* p) { delete static_cast<int*>(p); ++deletions; }};
        weak_owner = owner;
        auto buffer = require(interop::import_buffer<float>(context,
            {.device = token, .buffer = (__bridge void*)raw, .count = 1, .allocation_owner = owner}));
        auto lease = require(interop::export_buffer(context, buffer));
        owner.reset();
        buffer = {};
        check(!weak_owner.expired(), "buffer lease did not retain allocator owner");
        lease = {};
        check(weak_owner.expired() && deletions == 1, "allocator owner was not released exactly once");
        weak_owner.reset(); // Do not retain our own deleter-bearing weak control block.
        auto next_owner = std::make_shared<int>(2);
        auto replacement = require(interop::import_buffer<std::uint32_t>(context,
            {.device = token, .buffer = (__bridge void*)raw, .count = 1, .allocation_owner = next_owner}));
        check(replacement.size() == 1, "expired registry generation rejected a fresh import");
    }
    check(weak_device.expired(), "Metal interop registry retained its device through an allocator cycle");
    std::cout << "registry generation and allocator/device destruction passed\n";
}

void inside_list_and_errors(const Device& device) {
    auto context = require(interop::open(device));
    auto native = std::make_shared<NativeKernels>(context);
    auto u = device.create_buffer<std::uint32_t>(count);
    auto f = device.create_buffer<float>(count);
    auto lu = require(interop::export_buffer(context, u));
    auto lf = require(interop::export_buffer(context, f));
    const std::array declarations{require(runes::interop::use(u, runes::ResourceAccess::read)),
                                  require(runes::interop::use(u, runes::ResourceAccess::write)),
                                  require(runes::interop::use(f, runes::ResourceAccess::read_write))};
    CommandEncoder commands;
    require(interop::record_compute(context, commands, declarations,
        [native, lu, lf](const interop::ComputeContext& borrowed) -> std::expected<void, Error> {
            dispatch_native((__bridge id<MTLComputeCommandEncoder>)borrowed.encoder, native->producer,
                            (__bridge id<MTLBuffer>)lu.buffer(), (__bridge id<MTLBuffer>)lf.buffer());
            return {};
        }));
    check(commands.dependency_count() == 0, "duplicate native uses created a self-dependency");
    auto first = stage_one(device), last = stage_two(device);
    require(commands.dispatch(first(u, f), count, 8));
    require(interop::record_compute(context, commands, declarations,
        [native, lu, lf](const interop::ComputeContext& borrowed) -> std::expected<void, Error> {
            dispatch_native((__bridge id<MTLComputeCommandEncoder>)borrowed.encoder, native->consumer,
                            (__bridge id<MTLBuffer>)lu.buffer(), (__bridge id<MTLBuffer>)lf.buffer());
            return {};
        }));
    require(commands.dispatch(last(u, f), count, 8));
    auto read_u = require(commands.download(u));
    auto read_f = require(commands.download(f));
    check(commands.dependency_count() >= 8, "native/Runes RAW/WAR/WAW dependencies absent");
    u = {}; f = {}; lu = {}; lf = {}; context = {}; native.reset();
    require(require(device.submit(std::move(commands))).wait());
    const auto actual_u = require(read_u.wait());
    const auto actual_f = require(read_f.wait());
    for (std::uint32_t i = 0; i != count; ++i) {
        check(actual_u[i] == (((((0xf1230000u ^ (i * 0x10001u)) + 0x00100001u) ^ 0xa5a5a5a5u) + 7u) ^ 0xff00ff00u),
              "inside-list native/Runes u32 hazards failed");
        check(actual_f[i] == float(i) * .25f + 2.5f, "inside-list native/Runes FP32 hazards failed");
    }
    context = require(interop::open(device));
    auto untouched = device.create_buffer<float>(1);
    Kernel1D write = [](BufferWrite<float> output) { output.write(0u, 42.f); };
    auto write_pipeline = require(device.compile(write));
    for (const bool throws : {false, true}) {
        CommandEncoder bad;
        require(bad.dispatch(write_pipeline(untouched), 1, 1));
        require(interop::record_compute(context, bad, {}, [throws](const auto&) -> std::expected<void, Error> {
            if (throws) throw std::runtime_error{"controlled native callback exception"};
            return failed("controlled native callback error");
        }));
        check(!device.submit(std::move(bad)), "failed native callback submitted a command buffer");
        check(require(untouched.download())[0] == 0.f, "failed native callback submitted its prior command prefix");
    }
    auto stream = require(device.create_stream());
    for (const bool explicit_stream : {false, true}) {
        CommandEncoder bad;
        require(bad.dispatch(write_pipeline(untouched), 1, 1));
        require(interop::record_compute(context, bad, {},
            [device, stream, untouched, explicit_stream](const auto&) mutable -> std::expected<void, Error> {
                CommandEncoder nested;
                const std::array<float, 1> data{123.f};
                if (auto encoded = nested.upload(untouched, std::span{data}); !encoded) return encoded;
                auto submitted = explicit_stream ? stream.submit(std::move(nested)) : device.submit(std::move(nested));
                check(!submitted && submitted.error().code == ErrorCode::invalid_control_flow,
                      "native compute callback reentered ordinary Runes submit");
                return std::unexpected(submitted.error());
            }));
        auto rejected = explicit_stream ? stream.submit(std::move(bad)) : device.submit(std::move(bad));
        check(!rejected && rejected.error().code == ErrorCode::invalid_control_flow,
              "recursive submit did not discard the native command buffer");
        check(require(untouched.download())[0] == 0.f, "rejected recursive submit executed a command prefix");
    }
    CommandEncoder successful;
    require(interop::record_compute(context, successful, {},
        [](const auto&) -> std::expected<void, Error> { return {}; }));
    auto submitted = require(stream.submit(std::move(successful)));
    auto promise = std::make_shared<std::promise<std::expected<Submission, Error>>>();
    auto future = promise->get_future();
    require(submitted.on_complete([stream, untouched, promise](const auto& status) mutable {
        if (!status) { promise->set_value(std::unexpected(status.error())); return; }
        CommandEncoder followup;
        const std::array<float, 1> data{321.f};
        if (auto encoded = followup.upload(untouched, std::span{data}); !encoded) {
            promise->set_value(std::unexpected(encoded.error())); return;
        }
        // No blocking wait on the completion thread.
        promise->set_value(stream.submit(std::move(followup)));
    }));
    require(require(future.get()).wait());
    check(require(untouched.download())[0] == 321.f, "ordinary host completion callback could not submit follow-up work");
    std::cout << "inside-list native hazards, retained callbacks and uncommitted error prefixes passed\n";
}

void ready_failure_and_acquire(const Device& device) {
    auto context = require(interop::open(device));
    auto native = require(interop::native_device(context));
    const auto mtl_device = (__bridge id<MTLDevice>)native.device();
    auto event = [mtl_device newSharedEvent];
    auto queue = [mtl_device newCommandQueue];
    auto commands = [queue commandBuffer];
    [commands encodeSignalEvent:event value:1];
    [commands commit];
    [commands waitUntilCompleted]; // Isolated ready-state preflight fixture, not the handoff chain.
    check(commands.status == MTLCommandBufferStatusCompleted, "ready-state native signal fixture failed");
    auto status = require(runes::interop::ProducerStatus::create());
    auto signal = require(interop::import_signal(context,
        {.device = native, .shared_event = (__bridge void*)event, .value = 1, .terminal_status = status}));
    auto other_device = require(runes::metal::create_device());
    auto other_context = require(interop::open(other_device));
    check(!interop::import_signal(other_context,
        {.device = native, .shared_event = (__bridge void*)event, .value = 1, .terminal_status = status}),
        "shared event with a foreign context lease was accepted");
    CommandEncoder foreign_acquire;
    check(!interop::acquire(other_context, foreign_acquire, {}, std::array{signal}) && foreign_acquire.empty(),
        "shared event lease crossed Runes device identity or mutated the encoder");
    CommandEncoder acquired;
    require(interop::acquire(context, acquired, {}, std::array{signal}));
    check(!acquired.empty(), "wait-only acquire did not record a marker");
    const auto before = acquired.dependency_count();
    check(!interop::acquire(context, acquired, {}, std::array{signal}) && acquired.dependency_count() == before,
          "second acquire changed a nonempty encoder");
    require(status.complete(failed("ready foreign failure")));
    check(!status.complete(), "ProducerStatus completed twice");
    check(!device.submit(std::move(acquired)), "producer failure after acquire escaped submit validation");
    CommandEncoder pristine;
    check(!interop::acquire(context, pristine, {}, std::array{signal}) && pristine.empty(), "ready failure mutated acquire encoder");
    std::atomic_uint callbacks{};
    require(signal.on_complete([&](auto result) { if (!result) ++callbacks; }));
    check(callbacks == 1, "failed imported signal did not preserve status callback");
    check(!interop::import_signal(context, {.device = native, .shared_event = (__bridge void*)event,
        .value = 0, .terminal_status = status}), "zero-valued timeline point accepted");
    check(!interop::import_signal(context, {.device = native, .shared_event = (__bridge void*)event,
        .value = 1}), "missing terminal status accepted");
    auto first_status = require(runes::interop::ProducerStatus::create());
    auto second_status = require(runes::interop::ProducerStatus::create());
    auto first_point = require(interop::import_signal(context,
        {.device = native, .shared_event = (__bridge void*)event, .value = 1, .terminal_status = first_status}));
    auto second_point = require(interop::import_signal(context,
        {.device = native, .shared_event = (__bridge void*)event, .value = 1, .terminal_status = second_status}));
    CommandEncoder repeated_point;
    require(interop::acquire(context, repeated_point, {}, std::array{first_point, second_point}));
    auto submitted = require(device.submit(std::move(repeated_point)));
    require(first_status.complete());
    require(second_status.complete(failed("second status on the same native point failed")));
    check(!submitted.wait(), "same native point discarded a distinct failed terminal status");
    check(!interop::export_signal(context, submitted), "known-failed Submission exported as a successful native lease");
    CommandEncoder wait_only;
    require(interop::acquire(context, wait_only, {}, std::array{first_point}));
    require(require(device.submit(std::move(wait_only))).wait());
    std::cout << "wait-only acquire and pending/ready terminal error preflight passed\n";
}
} // namespace

int main() {
    @autoreleasepool {
        try {
            auto device = require(runes::metal::create_device());
            aliases_and_preflight(device);
            automatic_heap_import(device);
            registry_lifetime();
            inside_list_and_errors(device);
            ready_failure_and_acquire(device);
            bidirectional(device);
            std::cout << "All native Metal interop tests passed on " << device.name() << ".\n";
            return 0;
        } catch (const std::exception& error) {
            std::cerr << error.what() << '\n';
            return 1;
        }
    }
}
