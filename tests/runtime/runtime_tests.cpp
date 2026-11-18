#include "../common/recording.hpp"
#include "../common/backend_device.hpp"
#ifdef RUNES_TEST_MSL
#include <runes/codegen/msl.hpp>
#endif
#include <runes/runtime/rhi/completion_source.hpp>
#ifdef RUNES_TEST_METAL
#include <runes/backends/metal.hpp>
#endif

#include <array>
#include <functional>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string_view>

using namespace runes;

namespace {
void check(bool condition, const char *message) {
    if (!condition) {
        throw std::runtime_error{message};
    }
}
template <typename T> T require(std::expected<T, Error> result) {
    if (!result) {
        throw std::runtime_error{result.error().describe()};
    }
    return std::move(*result);
}
void require(std::expected<void, Error> result) {
    if (!result) {
        throw std::runtime_error{result.error().describe()};
    }
}

void registration(const Context::DeviceFactory &factory) {
    Context context;
    require(context.register_backend("test", factory));
    check(!context.register_backend("test", factory), "duplicate backend accepted");
    check(!context.register_backend("", factory), "empty backend name accepted");
    check(!context.create_device("missing"), "unknown backend accepted");
    auto a = require(context.create_device("test"));
    auto b = require(context.create_device("test"));
    check(a.id() != 0 && a.id() != b.id(), "device identities are not unique");
    check(context.registered_backends() == std::vector<std::string>{"test"}, "backend enumeration failed");
    bool rejected = false;
    try {
        (void)Device{}.create_buffer<float>(1);
    } catch (const std::logic_error &) {
        rejected = true;
    }
    check(rejected, "invalid device still allocates resources");
}

void binding_layouts() {
    Kernel1D mixed = [](BufferRead<float> input, Uniform<float> scale, TextureRead<float4> image, SamplerRef sampler,
                        BufferWrite<float> output) {
        output.write(dispatch_id().x, input.read(dispatch_id().x) * scale.value() +
                                          extract<0>(image.sample_level(sampler, def(float2{0.5f, 0.5f}), 0.0f)));
    };
    const auto mixed_function = runes::tests::executable(mixed);
#ifdef RUNES_TEST_MSL
    auto artifact = require(codegen::compile_msl(mixed_function));
    const std::array<unsigned, 5> slots{0, 1, 0, 0, 2};
#endif
    check(mixed_function.parameters.size() == 5, "mixed parameter count is incorrect");
    for (std::size_t i = 0; i < mixed_function.parameters.size(); ++i) {
        check(mixed_function.parameters[i].name == "arg" + std::to_string(i),
              "parameter order is unstable");
#ifdef RUNES_TEST_MSL
        check(artifact.bindings.parameters[i].slot == slots[i], "MSL layout has incorrect physical slots");
#endif
    }
#ifdef RUNES_TEST_MSL
    check(artifact.bindings.metadata_buffer_slot == 3, "metadata binding collides with user bindings");
#endif

    Kernel1D empty = [] {};
    auto function = runes::tests::executable(empty);
    for (int i = 0; i < 20; ++i) {
        function.parameters.push_back({.name = "sampler" + std::to_string(i), .kind = runes::ParameterKind::sampler});
    }
    require(ir::validate(function));
#ifdef RUNES_TEST_MSL
    check(require(codegen::compile_msl(function)).bindings.uses_argument_buffer,
          "MSL sampler overflow did not select argument-buffer lowering");
#endif
    auto cpu = interpreter::create_device();
    require(cpu.implementation()->compile(std::make_shared<const ir::Function>(function), {}));
}

void ownership(Device &a, Device &b) {
    Kernel1D kernel = [](BufferWrite<std::uint32_t> out) { out.write(dispatch_id().x, 7u); };
    auto pipeline = require(a.compile(kernel));
    auto foreign = b.create_buffer<std::uint32_t>(4);
    CommandEncoder wrong_resource;
    require(wrong_resource.dispatch(pipeline(foreign), 4, 4));
    auto ticket = require(wrong_resource.download(foreign));
    check(!a.submit(std::move(wrong_resource)), "foreign resource accepted by same-backend device");
    check(ticket.ready() && !ticket.wait(), "rejected submission stranded its readback");

    CommandEncoder wrong_pipeline;
    require(wrong_pipeline.dispatch(pipeline(foreign), 4, 4));
    check(!b.submit(std::move(wrong_pipeline)), "foreign pipeline accepted");
    auto own = a.create_buffer<std::uint32_t>(4);
    CommandEncoder wrong_copy;
    require(wrong_copy.copy(own, foreign, 4));
    check(!a.submit(std::move(wrong_copy)), "cross-device copy was silently accepted");
    auto stream_a = require(a.create_stream());
    auto stream_b = require(b.create_stream());
    auto event = require(stream_a.signal());
    check(!stream_b.wait(event), "cross-device event was accepted");
    require(event.wait());
    check(event.ready(), "completed event is not ready");
    check(!Event{}.wait(), "empty event wait succeeded");
    check(!Stream{}.signal(), "invalid stream signaled an event");
}

void compilation_contract(Device &device) {
    const auto &impl = device.implementation();
    auto null = impl->compile(std::shared_ptr<const ir::Function>{}, {});
    check(!null && null.error().code == ErrorCode::invalid_program, "null IR reached backend compiler");
    Kernel1D empty = [] {};
    require(impl->compile(runes::tests::executable_ptr(empty), {}));
    for (const auto group : {ThreadgroupSize{0, 1, 1}, ThreadgroupSize{1, 0, 1}, ThreadgroupSize{1, 1, 0},
                             ThreadgroupSize{device.capabilities().max_threadgroup_size_x + 1, 1, 1}}) {
        const auto invalid = device.compile(empty, {.initial_threadgroup = group});
        check(!invalid && invalid.error().code == ErrorCode::invalid_binding,
              "invalid initial workgroup reached backend compiler");
    }
    // Interpreter axis limits permit these sizes individually. Their product
    // exceeds the thread count limit; the second also overflows uint64_t.
    auto cpu = interpreter::create_device();
    Kernel3D volume = [] {};
    for (const auto group : {ThreadgroupSize{65536, 65536, 1}, ThreadgroupSize{1u << 22, 1u << 22, 1u << 22}}) {
        const auto invalid = cpu.compile(volume, {.initial_threadgroup = group});
        check(!invalid && invalid.error().code == ErrorCode::invalid_binding,
              "initial workgroup volume exceeded the device limit");
    }
    require(cpu.compile(volume, {.initial_threadgroup = {std::numeric_limits<std::uint32_t>::max(), 1, 1}}));
    for (auto entry : {runes::EntryKind::vertex, runes::EntryKind::fragment}) {
        auto function = std::make_shared<ir::Function>(runes::tests::executable(empty));
        function->entry = entry;
        auto result = impl->compile(function, {});
        check(!result && result.error().code == ErrorCode::invalid_program, "non-compute IR reached backend compiler");
    }
    auto malformed = std::make_shared<ir::Function>(runes::tests::executable(empty));
    malformed->entry_block = ir::invalid_block;
    auto result = impl->compile(malformed, {});
    check(!result && result.error().code == ErrorCode::invalid_program, "malformed IR reached backend compiler");
}

void resource_descriptors(Device &device) {
    const auto &impl = device.implementation();
    for (auto usage : {BufferUsage::ordinary, BufferUsage::acceleration_build_input}) {
        auto buffer = impl->create_buffer({runes::type_of<float3>(), sizeof(float3), 3u, usage});
        check(buffer->owner == impl && buffer->device_id == device.id(), "buffer ownership differs");
        check(buffer->usage == usage && buffer->type == runes::type_of<float3>() &&
                  buffer->element_size == sizeof(float3) && buffer->count == 3u,
              "backend lost its buffer descriptor");
    }
    for (auto format : {rhi::TextureFormat::rgba32float, rhi::TextureFormat::depth32float}) {
        auto texture = impl->create_texture({3u, 2u, format});
        auto type = format == rhi::TextureFormat::rgba32float ? runes::type_of<float4>() : runes::type_of<float>();
        check(texture->owner == impl && texture->device_id == device.id(), "texture ownership differs");
        check(texture->type == type && texture->format == format && texture->width == 3 && texture->height == 2 &&
                  texture->size_bytes() == 6 * type.size_bytes(),
              "backend lost its texture descriptor");
    }
    auto sampler = impl->create_sampler(rhi::Filter::linear, rhi::AddressMode::repeat, rhi::AddressMode::clamp_to_edge);
    check(sampler->owner == impl && sampler->device_id == device.id() && sampler->filter == rhi::Filter::linear &&
              sampler->address_u == rhi::AddressMode::repeat && sampler->address_v == rhi::AddressMode::clamp_to_edge,
          "backend lost its sampler descriptor");
}

void raw_dispatch_contract(Device &device) {
    Kernel1D write = [](BufferWrite<std::uint32_t> output) { output.write(0u, 7u); };
    const auto &owner = device.implementation();
    const auto pipeline = require(owner->compile(runes::tests::executable_ptr(write), {}));
    const auto stream = require(owner->default_stream());
    auto output = device.create_buffer<std::uint32_t>(1);
    auto wrong_type = device.create_buffer<float>(1);
    const auto reject = [&](DispatchSize size, std::vector<rhi::ResourceBinding> bindings) {
        rhi::CommandList list;
        list.commands.emplace_back(rhi::DispatchCommand{pipeline, std::move(bindings), size, ThreadgroupSize::one(1)});
        auto status = rhi::submit_commands(owner, stream, std::move(list));
        check(!status && status.error().code == ErrorCode::invalid_binding,
              "invalid raw dispatch was accepted for enqueue");
    };
    reject(DispatchSize::one(0), {output.binding()});
    reject(DispatchSize::two(1, 2), {output.binding()});
    reject(DispatchSize::one(1), {});
    reject(DispatchSize::one(1), {wrong_type.binding()});
}

void initialized_resources(Device &device) {
    auto zero = device.create_buffer<std::uint32_t>(5);
    check(require(zero.download()) == std::vector<std::uint32_t>(5, 0u),
          "size-only allocation is no longer zero-initialized");
    std::array<std::uint32_t, 5> source{1u, 0xffffffffu, 0x80000000u, 0u, 17u};
    const auto expected = std::vector(source.begin(), source.end());
    auto complete = require(device.create_buffer<std::uint32_t>(source));
    source.fill(0u);
    check(require(complete.download()) == expected, "complete allocation upload lost data or retained host memory");
    check(require(device.create_buffer<float>(std::span<const float>{})).size() == 0,
          "empty initialized allocation failed");
    auto uniform = device.create_uniform<std::uint32_t>(0x80000001u);
    check(require(uniform.read()) == 0x80000001u, "uniform allocation returned before initialization");
}

// Failed initialization must not publish or retain an uninitialized resource.
class FailedUploadDevice final : public rhi::DeviceImpl {
  public:
    std::weak_ptr<rhi::BufferState> allocation;
    rhi::BackendKind kind() const noexcept override { return rhi::BackendKind::interpreter; }
    std::string name() const override { return "failed upload"; }
    DeviceCapabilities capabilities() const noexcept override { return {}; }
    std::shared_ptr<rhi::BufferState> create_buffer(rhi::BufferDesc descriptor) override {
        auto state = std::make_shared<rhi::BufferState>();
        rhi::initialize_resource(*state, descriptor, shared_from_this());
        allocation = state;
        return state;
    }
    std::shared_ptr<rhi::TextureState> create_texture(rhi::TextureDesc) override { return {}; }
    std::shared_ptr<rhi::SamplerState> create_sampler(rhi::Filter, rhi::AddressMode, rhi::AddressMode) override {
        return {};
    }
    std::expected<std::shared_ptr<rhi::StreamImpl>, Error> create_stream() override {
        return std::unexpected(Error{.code = ErrorCode::unsupported, .message = "injected upload failure"});
    }
    std::expected<std::shared_ptr<rhi::PipelineImpl>, Error> compile_impl(std::shared_ptr<const ir::Function>,
                                                                          CompileOptions) override {
        return std::unexpected(Error{.code = ErrorCode::unsupported, .message = "unused"});
    }
};

void initialization_failure() {
    auto implementation = std::make_shared<FailedUploadDevice>();
    Device device{implementation};
    const std::array<float, 2> source{1.f, 2.f};
    auto buffer = device.create_buffer<float>(source);
    check(!buffer && buffer.error().message == "injected upload failure" && implementation->allocation.expired(),
          "failed buffer initialization published or retained storage");
    auto immutable = device.create_immutable_buffer<float>(source);
    check(!immutable && immutable.error().message == "injected upload failure" && implementation->allocation.expired(),
          "failed immutable initialization published or retained storage");
    bool rejected = false;
    try {
        (void)device.create_uniform(3.f);
    } catch (const std::runtime_error &) {
        rejected = true;
    }
    check(rejected && implementation->allocation.expired(),
          "failed uniform initialization published or retained storage");
}

void transfers_and_streams(Device &device) {
    resource_descriptors(device);
    if (device.implementation()->kind() == rhi::BackendKind::metal) {
        for (const auto usage : {BufferUsage::ordinary, BufferUsage::acceleration_build_input}) {
            const auto buffer =
                device.implementation()->create_buffer({runes::type_of<float3>(), sizeof(float3), 3u, usage});
            check(buffer->usage == usage, "Metal allocation lost its buffer usage");
        }
        const auto ray_support = device.capabilities().ray_tracing;
        auto extension = device.implementation()->extension("runes.raytracing");
        check(static_cast<bool>(extension) == ray_support, "Metal ray capability and extension disagree");
        Kernel1D query = [](AccelRef scene) {
            (void)scene.occluded(Ray{float3{0.f, 0.f, 1.f}, float3{0.f, 0.f, -1.f}, 0.f, 10.f});
        };
        auto compiled = device.compile(query);
        check(static_cast<bool>(compiled) == ray_support, "Metal ray capability and compiler disagree");
        if (!ray_support) {
            check(extension.error().code == ErrorCode::unsupported && compiled.error().code == ErrorCode::unsupported,
                  "disabled Metal ray query error is incorrect");
        }
    }
    Kernel1D increment = [](BufferReadWrite<std::uint32_t> value) {
        const auto i = dispatch_id().x;
        value.write(i, value.read(i) + 1u);
    };
    auto pipeline = require(device.compile(increment));
    auto values = device.create_buffer<std::uint32_t>(8);
    const auto native_handle = values.state()->native_handle();
    auto producer = require(device.create_stream());
    auto consumer = require(device.create_stream());
    std::array<std::uint32_t, 8> initial{1, 2, 3, 4, 5, 6, 7, 8};
    CommandEncoder first;
    require(first.upload(values, std::span{initial}));
    initial.fill(999); // Upload owns a snapshot from recording time.
    require(first.dispatch(pipeline(values), 8, 4));
    auto submission = require(producer.submit(std::move(first)));
    check(!first.dispatch(pipeline(values), 8, 4), "submitted encoder can still be recorded into");
    auto point = submission.event();
    auto wait = require(consumer.wait(point));
    (void)wait;

    for (unsigned i = 0; i < 24; ++i) {
        CommandEncoder next;
        require(next.dispatch(pipeline(values), 8, 4));
        require(consumer.submit(std::move(next))); // Intentionally no host wait between submissions.
    }
    CommandEncoder last;
    auto result = require(last.download(values));
    check(!result.wait(), "unsubmitted readback should report an error, not block");
    auto finished = require(consumer.submit(std::move(last)));
    auto actual = require(result.wait());
    for (std::size_t i = 0; i < actual.size(); ++i) {
        check(actual[i] == i + 26, "stream order or cross-stream event visibility is incorrect");
    }
    require(finished.wait());
    check(finished.ready() && result.ready(), "completion polling failed");
    check(values.state()->native_handle() == native_handle, "resource allocation changed between submissions");

    require(require(producer.wait(finished.event())).wait());
    require(producer.synchronize());
    const std::array<std::uint32_t, 2> patch{80, 90};
    CommandEncoder update;
    require(update.upload(values, std::span<const std::uint32_t>{patch}, 3));
    auto patched = require(update.download(values));
    require(require(device.submit(std::move(update))).wait());
    auto patched_values = require(patched.wait());
    check(patched_values[2] == 28 && patched_values[3] == 80 && patched_values[4] == 90 && patched_values[5] == 31,
          "partial upload overwrote neighboring elements");
    require(values.upload_at(0, 123));
    check(require(values.download_at(0)) == 123, "synchronous host access does not use device storage");

    auto empty = device.create_buffer<std::uint32_t>(0);
    CommandEncoder zero;
    require(zero.upload(empty, std::span<const std::uint32_t>{}));
    auto empty_result = require(zero.download(empty));
    require(require(device.submit(std::move(zero))).wait());
    check(require(empty_result.wait()).empty(), "empty resource transfer failed");
}

void resource_usage_aliases() {
    struct Resources final : rhi::ExtensionCommand {
        std::vector<rhi::ResourceUsage> usages;
        std::vector<rhi::ResourceUsage> resource_usages() const override { return usages; }
        std::expected<void, Error> validate(DeviceId) const override { return {}; }
        std::expected<void, Error> encode(const rhi::NativeCommandContext &) const override { return {}; }
    };
    constexpr std::array accesses{runes::ResourceAccess::read, runes::ResourceAccess::write,
                                  runes::ResourceAccess::read_write};
    for (const std::size_t count : {0, 1, 2, 8, 32, 128, 256, 257, 512}) {
        std::vector<std::shared_ptr<rhi::ResourceState>> resources(count);
        // Keep a null entry: usage derivation must preserve it for validation.
        for (std::size_t i = 1; i < count; ++i) resources[i] = std::make_shared<rhi::ResourceState>();
        for (const auto first : accesses) {
            for (const auto second : accesses) {
                auto command = std::make_shared<Resources>();
                for (std::size_t i = 0; i < count; ++i) {
                    command->usages.push_back({resources[i], first, rhi::PipelineStage::graphics});
                    command->usages.push_back(command->usages.back());
                }
                for (std::size_t i = count; i != 0; --i)
                    command->usages.push_back({resources[i - 1], second, rhi::PipelineStage::graphics});
                const auto usages = rhi::command_usages(command);
                check(usages.size() == count, "resource aliases were not merged exactly once");
                for (std::size_t i = 0; i < count; ++i) {
                    check(usages[i].resource == resources[i], "resource merging changed first-use order");
                    check(usages[i].access == (first == second ? first : runes::ResourceAccess::read_write),
                          "resource merging lost a read or write");
                    check(usages[i].stage == rhi::PipelineStage::graphics, "resource merging lost the pipeline stage");
                }
            }
        }
    }
}

void dependency_graph(Device &device) {
    auto buffer = device.create_buffer<std::uint32_t>(1);
    const std::array<std::uint32_t, 1> one{1}, two{2};
    CommandEncoder commands;
    require(commands.upload(buffer, std::span<const std::uint32_t>{one}));
    auto read_a = require(commands.download(buffer));
    auto read_b = require(commands.download(buffer));
    require(commands.upload(buffer, std::span<const std::uint32_t>{two}));
    auto read_c = require(commands.download(buffer));
    check(commands.dependency_count() == 6, "last-writer/outstanding-readers dependencies are incomplete");
    require(require(device.submit(std::move(commands))).wait());
    check(require(read_a.wait())[0] == 1 && require(read_b.wait())[0] == 1 && require(read_c.wait())[0] == 2,
          "transfer dependencies produced incorrect snapshots");

    Kernel1D alias = [](BufferWrite<std::uint32_t> out, BufferRead<std::uint32_t> in) {
        out.write(dispatch_id().x, in.read(dispatch_id().x) + 1u);
    };
    auto pipeline = require(device.compile(alias));
    CommandEncoder aliases;
    require(aliases.dispatch(pipeline(buffer, buffer), 1, 1));
    auto read = require(aliases.download(buffer));
    check(aliases.dependency_count() == 1, "read alias erased a write in the same command");
    require(require(device.submit(std::move(aliases))).wait());
    check(require(read.wait())[0] == 3, "aliased dispatch/readback failed");
}

void texture_transfers(Device &device) {
    auto image = device.create_texture2d<float4>(17, 3);
    std::vector<float4> pixels(51);
    for (std::size_t i = 0; i < pixels.size(); ++i) {
        pixels[i] = float4{static_cast<float>(i), 2, 3, 4};
    }
    CommandEncoder commands;
    require(commands.upload(image, std::span<const float4>{pixels}));
    auto result = require(commands.download(image));
    require(require(device.submit(std::move(commands))).wait());
    check(require(result.wait()) == pixels, "texture transfer row padding was not handled");

    auto uniform = device.create_uniform<std::uint32_t>(0);
    auto output = device.create_buffer<std::uint32_t>(1);
    Kernel1D read_uniform = [](Uniform<std::uint32_t> value, BufferWrite<std::uint32_t> out) {
        out.write(def(0u), value.value());
    };
    auto pipeline = require(device.compile(read_uniform));
    CommandEncoder update;
    require(update.update(uniform, 42u));
    require(update.dispatch(pipeline(uniform, output), 1, 1));
    auto uniform_result = require(update.download(output));
    require(require(device.submit(std::move(update))).wait());
    check(require(uniform_result.wait())[0] == 42u, "recorded uniform update is not ordered before dispatch");
}

void lifetime(const Context::DeviceFactory &factory) {
    for (int iteration = 0; iteration < 4; ++iteration) {
        Readback<std::uint32_t> result;
        {
            auto device = require(factory());
            auto stream = require(device.create_stream());
            auto output = device.create_buffer<std::uint32_t>(32);
            Kernel1D fill = [](BufferWrite<std::uint32_t> out) { out.write(dispatch_id().x, 19u); };
            auto pipeline = require(device.compile(fill));
            CommandEncoder commands;
            require(commands.dispatch(pipeline(output), 32, 8));
            result = require(commands.download(output));
            require(stream.submit(std::move(commands)));
        } // Device, stream, resource, pipeline, and Submission handles all disappear before the readback
          // wait.
        const std::vector<std::uint32_t> expected(32, 19);
        auto first = require(result.wait());
        check(first == expected, "in-flight resources were released too early");
        first.front() = 7;
        auto second = require(result.wait());
        check(second == expected, "modifying a readback result changed its retained snapshot");
        result = {};
        check(first.front() == 7 && second == expected,
              "owning readback results depended on the readback handle lifetime");
    }
}

void failed_event() {
    auto device = interpreter::create_device();
    auto source = require(device.create_stream());
    auto target = require(device.create_stream());
    Kernel1D invalid = [](BufferWrite<std::uint32_t> out) { out.write(def(99u), 1u); };
    auto buffer = device.create_buffer<std::uint32_t>(1);
    auto pipeline = require(device.compile(invalid));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(buffer), 1, 1));
    auto submission = require(source.submit(std::move(commands)));
    auto dependent = require(target.wait(submission.event()));
    check(!dependent.wait(), "event wait lost its producer's execution failure");

    check(submission.ready(), "failed producer is not ready");
    auto consumer = require(device.create_stream());
    CommandEncoder recorded;
    auto result = require(recorded.download(buffer));
    require(recorded.wait(submission.event()));
    auto failed = require(consumer.submit(std::move(recorded)));
    check(!failed.wait(), "recorded wait skipped a completed producer's failure");
    check(result.ready() && !result.wait(), "readback lost its recorded dependency failure");

    auto wait_stream = require(device.create_stream());
    CommandEncoder wait_only;
    require(wait_only.wait(submission.event()));
    check(!require(wait_stream.submit(std::move(wait_only))).wait(), "wait-only batch lost failure");
    CommandEncoder later;
    auto later_read = require(later.download(buffer));
    check(!require(wait_stream.submit(std::move(later))).wait(), "wait-only batch lost its next-work dependency");
    check(!later_read.wait(), "next-work readback lost its wait-only dependency failure");
}

void recorded_event_waits(Device &device, Device &foreign) {
    auto a = device.create_buffer<std::uint32_t>(8);
    auto b = device.create_buffer<std::uint32_t>(8);
    auto out = device.create_buffer<std::uint32_t>(8);
    auto producer_a = require(device.create_stream());
    auto producer_b = require(device.create_stream());
    auto consumer = require(device.create_stream());
    const std::array<std::uint32_t, 8> av{1, 2, 3, 4, 5, 6, 7, 8};
    const std::array<std::uint32_t, 8> bv{11, 12, 13, 14, 15, 16, 17, 18};
    CommandEncoder upload_a, upload_b;
    require(upload_a.upload(a, std::span{av}));
    require(upload_b.upload(b, std::span{bv}));
    auto first = require(producer_a.submit(std::move(upload_a)));
    auto second = require(producer_b.submit(std::move(upload_b)));
    Kernel1D add = [](BufferRead<std::uint32_t> x, BufferRead<std::uint32_t> y, BufferWrite<std::uint32_t> z) {
        auto i = dispatch_id().x;
        z.write(i, x.read(i) + y.read(i));
    };
    auto pipeline = require(device.compile(add));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(a, b, out), 8, 4));
    auto read = require(commands.download(out));
    // Added after work: both events must still order the entire batch.
    require(commands.wait(first.event()));
    require(commands.wait(first.event()));
    require(commands.wait(second.event()));
    require(require(consumer.submit(std::move(commands))).wait());
    auto actual = require(read.wait());
    for (std::size_t i = 0; i < av.size(); ++i)
        check(actual[i] == av[i] + bv[i], "recorded cross-stream dependencies did not order all work");
    check(!commands.wait(first.event()), "moved encoder accepted an event wait");

    CommandEncoder empty;
    check(!empty.wait(Event{}) && empty.empty(), "empty event changed the encoder");
    rhi::CompletionSource pending{device.id()};
    auto point = pending.submission().event();
    require(empty.wait(point));
    require(empty.wait(point));
    check(!point.ready() && !empty.empty(), "recording a pending event blocked or discarded the wait");
    pending.finish();
    CommandEncoder wait_only;
    require(wait_only.wait(first.event()));
    require(wait_only.wait(first.event()));
    require(require(consumer.submit(std::move(wait_only))).wait());

    auto other = require(require(foreign.create_stream()).signal());
    CommandEncoder wrong;
    require(wrong.wait(other));
    auto wrong_read = require(wrong.download(out));
    check(!consumer.submit(std::move(wrong)), "foreign recorded event was accepted");
    check(wrong_read.ready() && !wrong_read.wait(), "foreign-event rejection stranded the readback");
    require(other.wait());
}
} // namespace

int main(int argc, char **argv) {
    try {
        const std::string_view backend = argc > 1 ? argv[1] : "";
        Context::DeviceFactory factory = [backend] { return tests::create_device(backend); };
        if (auto probe = factory(); !probe) {
            std::cerr << probe.error().describe() << '\n';
            return probe.error().code == ErrorCode::backend_unavailable ? 77 : 1;
        }
        registration(factory);
        binding_layouts();
        resource_usage_aliases();
        auto a = require(factory());
        auto b = require(factory());
        ownership(a, b);
        compilation_contract(a);
        raw_dispatch_contract(a);
        initialized_resources(a);
        initialization_failure();
        transfers_and_streams(a);
        recorded_event_waits(a, b);
        dependency_graph(a);
        texture_transfers(a);
        lifetime(factory);
        failed_event();
        std::cout << "Runtime ownership, streams, transfers, dependencies, and layouts passed.\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
