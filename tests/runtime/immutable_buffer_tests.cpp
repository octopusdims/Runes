#include "../common/recording.hpp"
#include <runes/runtime/diagnostics.hpp>
#include "../common/backend_device.hpp"
#ifdef RUNES_TEST_MSL
#include <runes/codegen/msl.hpp>
#endif
#ifdef RUNES_TEST_NATIVE_INTEROP
#include <runes/interop/access.hpp>
#endif
#ifdef RUNES_TEST_VULKAN_INTEROP
#include <runes/interop/vulkan.hpp>
#endif
#ifdef RUNES_TEST_METAL_INTEROP
#include <runes/interop/metal.hpp>
#endif

#include <array>
#include <barrier>
#include <bit>
#include <cstring>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <future>
#include <iostream>
#include <limits>
#include <stdexcept>
#ifdef RUNES_TEST_SPIRV
#include <runes/codegen/spirv.hpp>
#endif

using namespace runes;
using namespace runes::dsl;
namespace rd = runes::detail;

namespace {
void check(bool condition, const char *message) {
    if (!condition) throw std::runtime_error{message};
}
template <typename T> T require(std::expected<T, Error> result) {
    if (!result) throw std::runtime_error{result.error().describe()};
    return std::move(*result);
}
void require(std::expected<void, Error> result) {
    if (!result) throw std::runtime_error{result.error().describe()};
}
template <typename T> void rejected(const std::expected<T, Error> &result) {
    check(!result && result.error().code == ErrorCode::invalid_binding, "immutable write was not rejected");
}
void run(const Device &device, BoundKernel kernel) {
    CommandEncoder encoder;
    require(encoder.dispatch(std::move(kernel), 1u));
    require(require(device.submit(std::move(encoder))).wait());
}
template <typename T>
concept HostUploadAt = requires(T value) { value.upload_at(0u, 1.f); };
template <typename T>
concept HostUpload = requires(T value, std::span<const float> data) { value.upload(data); };
template <typename T>
concept CapturedWrite = requires(T value) { value->write(0u, 1.f); };
template <typename T>
concept CapturedAtomic = requires(T value) { value->atomic_fetch_add(0u, 1u); };
static_assert(HostUploadAt<Buffer<float>> && HostUpload<Buffer<float>>);
static_assert(!HostUploadAt<ImmutableBuffer<float>> && !HostUpload<ImmutableBuffer<float>>);
static_assert(!CapturedWrite<ImmutableBuffer<float>> && !CapturedAtomic<ImmutableBuffer<std::uint32_t>>);
static_assert(!std::convertible_to<ImmutableBuffer<float>, Buffer<float>>);
static_assert(std::convertible_to<ImmutableBuffer<float>, BufferRead<float>>);
static_assert(!std::convertible_to<ImmutableBuffer<float>, BufferWrite<float>>);
static_assert(!std::convertible_to<ImmutableBuffer<float>, BufferReadWrite<float>>);
static_assert(rd::binding_compatible_v<BufferRead<float>, ImmutableBuffer<float>>);
static_assert(!rd::binding_compatible_v<BufferWrite<float>, ImmutableBuffer<float>>);
static_assert(!rd::binding_compatible_v<BufferReadWrite<float>, ImmutableBuffer<float>>);

void storage(const Device &device) {
    std::array input{1.f, -0.f, std::bit_cast<float>(0x7fc12345u)};
    auto values = require(device.create_immutable_buffer<float>(input));
    input[0] = 99.f;
    check(values.size() == 3 && !values.empty() && values.state()->is_immutable(), "immutable metadata incorrect");
    const auto words = values.state()->immutable_words();
    check(words.size() == 3 && words[0] == std::bit_cast<std::uint32_t>(1.f) && words[1] == 0x80000000u &&
              words[2] == 0x7fc12345u,
          "semantic words changed bits or aliased input");
    auto downloaded = require(values.download());
    check(downloaded[0] == 1.f && std::bit_cast<std::uint32_t>(downloaded[1]) == 0x80000000u &&
              std::bit_cast<std::uint32_t>(downloaded[2]) == 0x7fc12345u,
          "immutable download changed bits");
    check(!values.download_at(3), "host out-of-bounds immutable download accepted");
    check(!ImmutableBuffer<float>{}.download(), "empty handle download accepted");
    auto empty = require(device.create_immutable_buffer<float>(std::span<const float>{}));
    check(empty.empty() && require(empty.download()).empty() && empty.state()->is_immutable(),
          "zero-count storage incorrect");

    float3 vector;
    std::memset(&vector, 0xa5, sizeof(vector));
    vector[0] = 1.f;
    vector[1] = -0.f;
    vector[2] = 3.f;
    auto packed = require(device.create_immutable_buffer<float3>(std::span{&vector, 1}));
    check(packed.state()->immutable_words().size() == 3, "vector ABI padding entered facts");
    auto bytes = require(rhi::download_buffer(packed.state(), 0, sizeof(vector)));
    for (std::size_t i = 3 * sizeof(float); i < sizeof(vector); ++i)
        check(bytes[i] == std::byte{0}, "vector padding was not canonicalized");
    float3x3 matrix;
    std::memset(&matrix, 0xa5, sizeof(matrix));
    for (unsigned c = 0; c < 3; ++c)
        for (unsigned r = 0; r < 3; ++r) matrix(r, c) = float(c * 3 + r + 1);
    auto matrices = require(device.create_immutable_buffer<float3x3>(std::span{&matrix, 1}));
    auto matrix_words = matrices.state()->immutable_words();
    check(matrix_words.size() == 9, "matrix ABI padding entered facts");
    for (unsigned i = 0; i < 9; ++i)
        check(matrix_words[i] == std::bit_cast<std::uint32_t>(float(i + 1)), "matrix semantic lane order incorrect");
    bytes = require(rhi::download_buffer(matrices.state(), 0, sizeof(matrix)));
    for (unsigned c = 0; c < 3; ++c)
        for (unsigned i = 12; i < 16; ++i) check(bytes[c * 16 + i] == std::byte{0}, "matrix padding not canonicalized");

    auto target = device.create_buffer<float>(3);
    CommandEncoder encoder;
    require(encoder.copy<float>(values, target, 3));
    auto readback = require(encoder.download(values));
    require(require(device.submit(std::move(encoder))).wait());
    check(require(target.download_at(0)) == 1.f && require(readback.wait())[0] == 1.f,
          "immutable read transfer failed");
    Kernel1D host_read = [values] { (void)values.download_at(0); };
    check(host_read.build_error().has_value(), "host read allowed during recording");
}

void cache_resource_ownership(const Device &device) {
    auto build = [&](ImmutableBuffer<float> buffer) {
        Kernel1D kernel = [buffer](BufferWrite<float> output) { output.write(0u, buffer->read(0u)); };
        return require(device.compile(kernel));
    };
    auto a = require(device.create_immutable_buffer<float>(std::array{31.f}));
    auto b = require(device.create_immutable_buffer<float>(std::array{31.f}));
    std::weak_ptr<rhi::BufferState> original = a.state();
    auto first = build(a);
    auto second = build(b);
    first = {};
    a = {};
    check(original.expired(), "cached code retained a different invocation's immutable resource");
    auto output = device.create_buffer<float>(1);
    run(device, second(output));
    check(require(output.download_at(0)) == 31.f, "cached code lost the current invocation's capture");
}

void captures_and_cache(const Device &device) {
    auto make = [&](float value) {
        const std::array initial{value};
        return require(device.create_immutable_buffer<float>(initial));
    };
    const auto a = make(7.f), b = make(11.f);
    auto output = device.create_buffer<float>(1);
    auto record = [](ImmutableBuffer<float> input) {
        return Kernel1D{[input](BufferWrite<float> result) { result.write(0u, input->read(0u) + 2.f); }};
    };
    auto ka = record(a), kb = record(b);
    // Drop every pipeline, then rebind the detached native artifact to a
    // fresh wrapper. No resource or device lifetime should rely on the LRU.
    {
        auto other = record(make(17.f));
        { auto transient = require(device.compile(other)); }
        CompilationDiagnostics rebound;
        auto restored = require(device.compile(other, {.diagnostics = &rebound}));
        check(rebound.preparation_cache_hit, "releasing a pipeline discarded its prepared recording");
        if (rebound.backend_cache_lookup)
            check(rebound.backend_cache_hit && !rebound.native_pipeline_creation_ms &&
                      !rebound.spirv_codegen_and_validation_ms, "released native program was recompiled");
        run(device, restored(output));
        check(require(output.download_at(0)) == 19.f, "restored program lost captured resource");
    }
    check(runes::tests::bindings(ka).size() == 1 &&
              runes::tests::bindings(ka)[0].descriptor.access == runes::ResourceAccess::read,
          "immutable capture is not read-only");
    CompilationDiagnostics first, repeated, changed, policy;
    auto pa = require(device.compile(ka, {.diagnostics = &first}));
    auto repeat = require(device.compile(ka, {.diagnostics = &repeated}));
    auto pb = require(device.compile(kb, {.diagnostics = &changed}));
    auto different_policy = require(device.compile(ka, {.max_growth_percent = 49, .diagnostics = &policy}));
    check(!first.preparation_cache_hit && repeated.preparation_cache_hit &&
              !changed.preparation_cache_hit && !policy.preparation_cache_hit,
          "recording identity or options missing from preparation key");
    check(repeated.preparation.expansion_ms == 0 && repeated.preparation.optimization_ms == 0,
          "preparation cache hit replayed old stage timings");
    if (repeated.backend_cache_lookup)
        check(repeated.backend_cache_hit, "identical immutable compilation missed cache");
    if (changed.backend_cache_lookup) check(!changed.backend_cache_hit, "different immutable content reused cache");
    if (policy.backend_cache_lookup) check(!policy.backend_cache_hit, "different optimization policy reused cache");
    if (device.implementation()->kind() == rhi::BackendKind::cpu) {
        check(first.cpu_object_cache_hit == false && repeated.cpu_program_cache_hit == true &&
                  !repeated.cpu_object_cache_hit &&
                  changed.cpu_object_cache_hit == false && policy.cpu_object_cache_hit == false,
              "CPU immutable object-cache content/policy identity is incorrect");
    }
    // Equal prepared IR must still use distinct preparation-policy keys.
    CompilationDiagnostics region_policy, repeated_region_policy;
    auto one_body = require(device.compile(ka, {.max_specializations_per_region = 1, .diagnostics = &region_policy}));
    auto repeat_one_body =
        require(device.compile(ka, {.max_specializations_per_region = 1, .diagnostics = &repeated_region_policy}));
    check(ir::preparation_cache_hash(*pa.prepared_ir(), true, false) ==
              ir::preparation_cache_hash(*one_body.prepared_ir(), true, false),
          "policy-key fixture unexpectedly changed prepared IR");
    if (region_policy.backend_cache_lookup)
        check(!region_policy.backend_cache_hit && repeated_region_policy.backend_cache_hit,
              "per-region policy change/repetition used the wrong backend cache entry");
    if (device.implementation()->kind() == rhi::BackendKind::cpu)
        check(region_policy.cpu_object_cache_hit == false && repeated_region_policy.cpu_program_cache_hit == true &&
                  !repeated_region_policy.cpu_object_cache_hit,
              "CPU object cache ignored the per-region specialization policy");
    run(device, one_body(output));
    check(require(output.download_at(0)) == 9.f, "per-region policy changed output");
    run(device, repeat_one_body(output));
    check(require(output.download_at(0)) == 9.f, "repeated per-region policy changed output");
    run(device, pa(output));
    check(require(output.download_at(0)) == 9.f, "first capture value incorrect");
    run(device, pb(output));
    check(require(output.download_at(0)) == 13.f, "cache reused another immutable capture");
    run(device, repeat(output));
    check(require(output.download_at(0)) == 9.f, "repeated capture value incorrect");
    run(device, different_policy(output));
    check(require(output.download_at(0)) == 9.f, "policy fallback changed output");
    run(device, require(device.compile(ka, {.optimize_ir = false}))(output));
    check(require(output.download_at(0)) == 9.f, "optimization-disabled output changed");
    run(device, require(device.compile(ka, {.immutable_fact_bytes = 0}))(output));
    check(require(output.download_at(0)) == 9.f, "fact budget fallback changed output");
    const auto &function = runes::tests::executable(ka);
    check(ir::preparation_cache_hash(function, true, false, 1) != ir::preparation_cache_hash(function, true, false, 2),
          "cache ignored preparation context");

    Kernel1D formal = [](BufferRead<float> source, BufferWrite<float> target) { target.write(0u, source.read(0u)); };
    run(device, require(device.compile(formal))(b, output));
    check(require(output.download_at(0)) == 11.f, "immutable formal binding failed");
    Callable<float(BufferRead<float>)> read = [](BufferRead<float> data) { return data.read(0u); };
    Kernel1D callable = [a, read](BufferWrite<float> target) { target.write(0u, read(a)); };
    run(device, require(device.compile(callable))(output));
    check(require(output.download_at(0)) == 7.f, "immutable Callable conversion failed");
    auto retained = [&] { return require(device.compile(record(make(17.f)))); }();
    run(device, retained(output));
    check(require(output.download_at(0)) == 19.f, "immutable capture did not retain lifetime");

    const std::array initial{3.f};
    auto dynamic = require(device.create_buffer<float>(initial));
    Kernel1D live = [dynamic](BufferWrite<float> target) { target.write(0u, dynamic->read(0u)); };
    auto pipeline = require(device.compile(live));
    require(dynamic.upload_at(0, 5.f));
    run(device, pipeline(output));
    check(require(output.download_at(0)) == 5.f, "ordinary buffer was incorrectly frozen");

    if (device.implementation()->kind() == rhi::BackendKind::interpreter) {
        Kernel1D bounds = [a](BufferWrite<float> result) {
            const auto index = dispatch_id().x;
            result.write(index, a->read(index));
        };
        auto destination = device.create_buffer<float>(2);
        CommandEncoder encoder;
        require(encoder.dispatch(require(device.compile(bounds))(destination), 2u));
        const auto completed = require(device.submit(std::move(encoder))).wait();
        check(!completed && completed.error().code == ErrorCode::out_of_bounds,
              "immutable specialization removed the bounds/effect anchor");
    }
}

void storage_policy(const Device &device) {
    // Deterministic ownership checks, not a sampled process-memory benchmark.
    const std::vector<unsigned> words(1u << 20, 0x12345678u);
    const auto large = require(device.create_immutable_buffer<unsigned>(words));
    const auto boundary = require(device.create_immutable_buffer<unsigned>(
        std::span<const unsigned>{words}.first(immutable_buffer_fact_limit / sizeof(unsigned))));
    const auto beyond = require(device.create_immutable_buffer<unsigned>(
        std::span<const unsigned>{words}.first(immutable_buffer_fact_limit / sizeof(unsigned) + 1)));
    check(boundary.state()->has_immutable_contents() &&
              boundary.state()->immutable_words().size_bytes() == immutable_buffer_fact_limit,
          "bounded fact retention lost the exact boundary");
    for (const auto &buffer : {large, beyond})
        check(buffer.state()->is_immutable() && !buffer.state()->has_immutable_contents() &&
                  buffer.state()->immutable_words().empty(),
              "large immutable storage retained an unbounded host mirror");
    check(require(large.download_at(words.size() - 1)) == words.back(), "opaque large storage changed payload");

    const std::array small_words{0x80000000u, 0x7fc12345u};
    const auto opaque = require(device.create_immutable_buffer<unsigned>(small_words, ImmutableBufferPolicy::opaque));
    check(opaque.state()->is_immutable() && !opaque.state()->has_immutable_contents() &&
              opaque.state()->immutable_words().empty(),
          "explicit opaque policy retained facts");
    auto output = device.create_buffer<uint4>(1);
    Kernel1D kernel = [large, opaque](BufferWrite<uint4> out) {
        out.write(0u, make_uint4(large->read(0u), large->read((1u << 20) - 1u), opaque->read(0u), opaque->read(1u)));
    };
    for (const bool optimized : {false, true}) {
        CompilationDiagnostics diagnostics;
        const auto pipeline = require(device.compile(kernel, {.optimize_ir = optimized, .diagnostics = &diagnostics}));
        run(device, pipeline(output));
        check(require(output.download_at(0)) == uint4{words.front(), words.back(), small_words[0], small_words[1]},
              "opaque reads changed payload bits");
        check(diagnostics.preparation.optimizations.fact_bytes == 0,
              "opaque capture supplied partial or invalid table facts");
    }
    rejected(rhi::upload_buffer(opaque.state(), std::as_bytes(std::span{small_words})));
    const auto record = [](ImmutableBuffer<unsigned> input) {
        return Kernel1D{
            [input](BufferWrite<uint4> out) { out.write(0u, make_uint4(input->read(0u), input->read(1u), 3u, 5u)); }};
    };
    const std::array other_words{11u, 19u};
    const auto other = require(device.create_immutable_buffer<unsigned>(other_words, ImmutableBufferPolicy::opaque));
    CompilationDiagnostics first_diagnostics, next_diagnostics;
    const auto first = require(device.compile(record(opaque), {.diagnostics = &first_diagnostics}));
    const auto next = require(device.compile(record(other), {.diagnostics = &next_diagnostics}));
    run(device, first(output));
    check(require(output.download_at(0)) == uint4{small_words[0], small_words[1], 3u, 5u},
          "opaque first capture changed bits");
    run(device, next(output));
    check(require(output.download_at(0)) == uint4{other_words[0], other_words[1], 3u, 5u},
          "opaque cache reused stale contents");
    if (next_diagnostics.cpu_object_cache_hit.has_value())
        check(*next_diagnostics.cpu_object_cache_hit, "CPU retained opaque values in its native object cache key");
    std::cout << "immutable policy: 4194304 payload bytes, 0 retained fact bytes\n";
}

void specialization_bindings(const Device &device) {
    const std::array original_words{7.f}, changed_words{11.f};
    auto original = require(device.create_immutable_buffer<float>(original_words));
    auto equivalent = require(device.create_immutable_buffer<float>(original_words));
    auto changed = require(device.create_immutable_buffer<float>(changed_words));
    auto mutable_copy = require(device.create_buffer<float>(original_words));
    auto output = device.create_buffer<float>(1);
    auto record = [](ImmutableBuffer<float> input) {
        return Kernel1D{[input](BufferWrite<float> target) { target.write(0u, input->read(0u) + 2.f); }};
    };
    auto kernel = record(original);
    auto function = std::make_shared<ir::Function>(runes::tests::executable(kernel));
    const auto &owner = device.implementation();
    const auto captures = runes::tests::bindings(kernel);
    auto pipeline = require(owner->compile(function, {}, captures));
    auto same_kernel = record(equivalent);
    const auto same_function = runes::tests::executable_ptr(same_kernel);
    const auto same_captures = runes::tests::bindings(same_kernel);
    CompilationDiagnostics original_diagnostics, equivalent_diagnostics;
    std::barrier concurrent{2};
    auto concurrent_compile = std::async(std::launch::async, [&] {
        concurrent.arrive_and_wait();
        return require(owner->compile(function, {.diagnostics = &original_diagnostics}, captures));
    });
    concurrent.arrive_and_wait();
    auto same_pipeline = require(owner->compile(same_function, {.diagnostics = &equivalent_diagnostics}, same_captures));
    auto concurrent_pipeline = concurrent_compile.get();
    if (owner->kind() == rhi::BackendKind::vulkan || owner->kind() == rhi::BackendKind::metal) {
        check(same_pipeline == pipeline && concurrent_pipeline == pipeline &&
                  original_diagnostics.backend_cache_hit && equivalent_diagnostics.backend_cache_hit,
              "concurrent equal-content requests missed the published backend pipeline");
    }
    const auto stream = require(device.implementation()->default_stream());
    auto dispatch = [&](const std::shared_ptr<rhi::PipelineImpl> &selected, rhi::ResourceBinding input) {
        rhi::CommandList commands;
        std::vector bindings{output.binding(), std::move(input)};
        commands.commands.push_back(
            rhi::DispatchCommand{selected, std::move(bindings), DispatchSize::one(1)});
        return rhi::submit_commands(device.implementation(), stream, std::move(commands));
    };
    for (const auto &selected : {pipeline, same_pipeline, concurrent_pipeline}) {
        for (const auto &input : {original, equivalent}) {
            require(require(dispatch(selected, input.binding()))->wait());
            check(require(output.download_at(0)) == 9.f, "equal immutable content failed specialization binding");
        }
        rejected(dispatch(selected, changed.binding()));
        rejected(dispatch(selected, mutable_copy.binding()));
    }
    // Without shared facts, ordinary low-level rebinding remains supported.
    auto generic =
        require(device.implementation()->compile(function, {.optimize_ir = false}, runes::tests::bindings(kernel)));
    require(require(dispatch(generic, changed.binding()))->wait());
    check(require(output.download_at(0)) == 13.f, "generic pipeline acquired an immutable specialization restriction");
    require(mutable_copy.upload_at(0u, 19.f));
    require(require(dispatch(generic, mutable_copy.binding()))->wait());
    check(require(output.download_at(0)) == 21.f, "ordinary mutable binding was frozen by specialization validation");
}

class WriteExtension final : public rhi::ExtensionCommand {
    std::shared_ptr<rhi::BufferState> _state;

  public:
    explicit WriteExtension(std::shared_ptr<rhi::BufferState> state) : _state{std::move(state)} {}
    std::vector<rhi::ResourceUsage> resource_usages() const override {
        return {{_state, runes::ResourceAccess::read}, {_state, runes::ResourceAccess::write}};
    }
    std::expected<void, Error> validate(DeviceId) const override { return {}; }
    std::expected<void, Error> encode(const rhi::NativeCommandContext &) const override {
        throw std::runtime_error{"immutable write extension reached backend"};
    }
};

void write_guards(const Device &device) {
    const std::array data{23.f};
    auto fixed = require(device.create_immutable_buffer<float>(data));
    auto ordinary = require(device.create_buffer<float>(data));
    rejected(rhi::upload_buffer(fixed.state(), std::as_bytes(std::span{data})));
    auto raw_submit = [&](rhi::RecordedCommand command) {
        rhi::CommandList list;
        list.commands.push_back(std::move(command));
        // Supplied usage metadata cannot hide writes from validation.
        list.usages.push_back({{fixed.state(), runes::ResourceAccess::read}});
        return rhi::submit_commands(device.implementation(), require(device.implementation()->default_stream()),
                                    std::move(list));
    };
    rejected(raw_submit(rhi::BufferCopyCommand{ordinary.state(), fixed.state(), 0, 0, 1}));
    rejected(raw_submit(rhi::BufferCopyCommand{fixed.state(), fixed.state(), 0, 0, 1}));
    Kernel1D writer = [](BufferWrite<float> target) { target.write(0u, 99.f); };
    auto native_pipeline =
        require(device.implementation()->compile(std::make_shared<ir::Function>(runes::tests::executable(writer)), {}));
    rejected(raw_submit(
        rhi::DispatchCommand{native_pipeline, {fixed.binding()}, DispatchSize::one(1)}));
    auto pipeline = require(device.compile(require(Kernel::create(runes::tests::executable(writer)))));
    std::array bindings{fixed.binding()};
    CommandEncoder forged;
    rejected(forged.dispatch(require(pipeline.bind(bindings)), 1u));
    CommandEncoder extension;
    require(extension.append_extension(std::make_shared<WriteExtension>(fixed.state())));
    rejected(device.submit(std::move(extension)));
    bool reset_rejected = false;
    try {
        rhi::initialize_resource(*fixed.state(), {runes::type_of<float>(), sizeof(float), 1}, device.implementation());
    } catch (const std::logic_error &) {
        reset_rejected = true;
    }
    check(reset_rejected, "immutable resource descriptor could be reinitialized");
    check(fixed.state()->native_handle() == nullptr, "immutable storage exposed a writable native handle");
#ifdef RUNES_TEST_NATIVE_INTEROP
    rejected(runes::interop::detail::InteropAccess::make_use(fixed.state(), runes::type_of<float>(),
                                                             runes::ResourceAccess::read));
    rejected(runes::interop::detail::InteropAccess::make_use(fixed.state(), runes::type_of<float>(),
                                                             runes::ResourceAccess::write));
    rejected(runes::interop::detail::InteropAccess::wrap_buffer<float>(fixed.state()));
#endif
#ifdef RUNES_TEST_VULKAN_INTEROP
    if (device.implementation()->kind() == rhi::BackendKind::vulkan)
        rejected(vulkan::interop::detail::export_buffer_state(require(vulkan::interop::open(device)), fixed.state(),
                                                              runes::type_of<float>()));
#endif
#ifdef RUNES_TEST_METAL_INTEROP
    if (device.implementation()->kind() == rhi::BackendKind::metal)
        rejected(metal::interop::detail::export_buffer_state(require(metal::interop::open(device)), fixed.state(),
                                                             runes::type_of<float>()));
#endif
    check(require(fixed.download_at(0)) == 23.f, "a rejected operation changed immutable data");

    Kernel1D forged_capture = [fixed] {
        rd::capture_buffer<float, runes::ResourceAccess::write>(fixed.binding(), SourceLocation::current())
            .write(0u, 0.f);
    };
    check(forged_capture.build_error().has_value(), "forged writable immutable capture accepted");
}
void floating_specialization(const Device &device) {
    const std::array input{
        float4{0.f, -0.f, std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity()}};
    const auto immutable = require(device.create_immutable_buffer<float4>(input));
    const std::array path_input{std::numeric_limits<float>::max()};
    const auto path = require(device.create_buffer<float>(path_input));
    Kernel1D kernel = [&](BufferWrite<float4> output) {
        const auto exponent = runes::scale(immutable->read(0u), -(path->read(0u) * 2.f));
        output.write(0u, runes::exp(exponent));
        output.write(1u, runes::exp2(exponent));
    };
    for (const bool optimize : {false, true}) {
        auto output = device.create_buffer<float4>(2);
        auto pipeline = require(device.compile(kernel, {.optimize_ir = optimize}));
        run(device, pipeline(output));
        const auto values = require(output.download());
        for (const auto &value : values) {
            check(std::isnan(value[0]) && std::isnan(value[1]), "zero times overflow lost its NaN in an exponential");
            check(std::bit_cast<std::uint32_t>(value[2]) == 0u && value[3] == std::numeric_limits<float>::infinity(),
                  "exponential infinity special values changed");
        }
    }
#ifdef RUNES_TEST_SPIRV
    const auto strict = require(codegen::compile_spirv(runes::tests::executable(kernel)));
    check(strict.uses_strict_float32 && strict.assembly.find("SignedZeroInfNanPreserve 32") != std::string::npos &&
              strict.assembly.find("RoundingModeRTE") == std::string::npos,
          "strict floating SPIR-V must preserve exceptions without imposing a new rounding mode");
    const auto fast = require(codegen::compile_spirv(runes::tests::executable(kernel), {.fast_math = true}));
    check(!fast.uses_strict_float32 && fast.assembly.find("SignedZeroInfNanPreserve") == std::string::npos,
          "fast floating SPIR-V unexpectedly requires strict modes");
    Kernel1D integers = [](BufferWrite<std::uint32_t> output) { output.write(0u, 7u); };
    check(!require(codegen::compile_spirv(runes::tests::executable(integers))).uses_strict_float32,
          "integer SPIR-V unnecessarily requires floating controls");
#endif
}

void subnormal_specialization(const Device &device) {
    const std::array input{float4{std::numeric_limits<float>::denorm_min(), -std::numeric_limits<float>::denorm_min(),
                                  std::numeric_limits<float>::min(), 1.f}};
    const auto immutable = require(device.create_immutable_buffer<float4>(input));
    Kernel1D kernel = [&](BufferWrite<uint4> output) {
        const auto value = immutable->read(0u);
        output.write(0u, bitcast<uint4>(runes::scale(value, 1e30f)));
        output.write(1u, bitcast<uint4>(runes::scale(value, 0x1p100f)));
        const auto intermediate = extract<2>(value) * .5f;
        Var<float> positive{0.f}, zero{0.f};
        if_(extract<0>(value) > 0.f, [&] { positive.store(1.f); });
        if_(extract<0>(value) == 0.f, [&] { zero.store(1.f); });
        output.write(2u, bitcast<uint4>(make_float4(intermediate * 0x1p100f, positive.load(), zero.load(), 0.f)));
    };
    std::array<std::vector<uint4>, 2> results;
    for (unsigned optimize = 0; optimize != 2; ++optimize) {
        auto output = device.create_buffer<uint4>(3);
        const auto pipeline = require(device.compile(kernel, {.optimize_ir = optimize != 0}));
        run(device, pipeline(output));
        results[optimize] = require(output.download());
    }
    for (unsigned row = 0; row != 3; ++row)
        for (unsigned lane = 0; lane != 4; ++lane)
            check(results[0][row][lane] == results[1][row][lane],
                  "specialization changed backend subnormal arithmetic or comparisons");
}

bool comparison_reference(std::uint32_t a, std::uint32_t b, unsigned operation) {
    const auto am = a & 0x7fffffffu, bm = b & 0x7fffffffu;
    const bool ordered = am <= 0x7f800000u && bm <= 0x7f800000u;
    const bool equal = a == b || (am == 0 && bm == 0);
    const auto key = [](std::uint32_t value) { return value ^ (value & 0x80000000u ? 0xffffffffu : 0x80000000u); };
    const bool less = key(a) < key(b) && !equal;
    const bool greater = key(a) > key(b) && !equal;
    switch (operation) {
    case 0:
        return ordered && equal;
    case 1:
        return !(ordered && equal);
    case 2:
        return ordered && less;
    case 3:
        return ordered && (less || equal);
    case 4:
        return ordered && greater;
    case 5:
        return ordered && (greater || equal);
    default:
        return am != 0;
    }
}

void floating_comparisons(const Device &device) {
    constexpr std::array<std::uint32_t, 20> patterns{0u,          0x80000000u, 1u,          0x80000001u, 0x007fffffu,
                                                     0x807fffffu, 0x00800000u, 0x80800000u, 0x3f000000u, 0xbf000000u,
                                                     0x3f800000u, 0xbf800000u, 0x7f7fffffu, 0xff7fffffu, 0x7f800000u,
                                                     0xff800000u, 0x7fc12345u, 0xffc12345u, 0x7f800001u, 0xff800001u};
    std::vector<float4> left, right;
    for (const auto a : patterns)
        for (std::size_t first = 0; first != patterns.size(); first += 4) {
            float4 x{}, y{};
            for (unsigned lane = 0; lane != 4; ++lane) {
                x[lane] = std::bit_cast<float>(a);
                y[lane] = std::bit_cast<float>(patterns[first + lane]);
            }
            left.push_back(x);
            right.push_back(y);
        }
    const auto input_a = require(device.create_buffer<float4>(left));
    const auto input_b = require(device.create_buffer<float4>(right));
    for (unsigned operation = 0; operation != 7; ++operation) {
        Kernel1D kernel = [&](BufferWrite<uint4> output) {
            const auto index = dispatch_id().x;
            const auto a = input_a->read(index), b = input_b->read(index);
            const auto compare = [&](Float x, Float y) {
                const auto predicate = [&] {
                    switch (operation) {
                    case 0:
                        return x == y;
                    case 1:
                        return x != y;
                    case 2:
                        return x < y;
                    case 3:
                        return x <= y;
                    case 4:
                        return x > y;
                    case 5:
                        return x >= y;
                    default:
                        return cast<bool>(x);
                    }
                }();
                return cast<std::uint32_t>(predicate);
            };
            if (operation == 6)
                output.write(index * 4u, cast<uint4>(cast<bool4>(a)));
            else
                output.write(index * 4u,
                             make_uint4(compare(extract<0>(a), extract<0>(b)), compare(extract<1>(a), extract<1>(b)),
                                        compare(extract<2>(a), extract<2>(b)), compare(extract<3>(a), extract<3>(b))));
            output.write(index * 4u + 1u,
                         make_uint4(compare(extract<0>(a), extract<0>(b)), compare(extract<1>(a), extract<1>(b)),
                                    compare(extract<2>(a), extract<2>(b)), compare(extract<3>(a), extract<3>(b))));
            output.write(index * 4u + 2u,
                         make_uint4(compare(extract<0>(a), Float{0.f}), compare(extract<1>(a), Float{0.f}),
                                    compare(extract<2>(a), Float{0.f}), compare(extract<3>(a), Float{0.f})));
            output.write(index * 4u + 3u,
                         make_uint4(compare(Float{0.f}, extract<0>(a)), compare(Float{0.f}, extract<1>(a)),
                                    compare(Float{0.f}, extract<2>(a)), compare(Float{0.f}, extract<3>(a))));
        };
        for (const bool optimize : {false, true}) {
            const auto pipeline = require(device.compile(kernel, {.optimize_ir = optimize}));
            auto output = device.create_buffer<uint4>(left.size() * 4u);
            CommandEncoder commands;
            require(commands.dispatch(pipeline(output), static_cast<std::uint32_t>(left.size())));
            require(require(device.submit(std::move(commands))).wait());
            const auto values = require(output.download());
            for (std::size_t row = 0; row != left.size(); ++row)
                for (unsigned lane = 0; lane != 4; ++lane) {
                    const auto a = std::bit_cast<std::uint32_t>(left[row][lane]);
                    const auto b = std::bit_cast<std::uint32_t>(right[row][lane]);
                    check(values[row * 4u][lane] == comparison_reference(a, b, operation) &&
                              values[row * 4u + 1u][lane] == comparison_reference(a, b, operation) &&
                              values[row * 4u + 2u][lane] == comparison_reference(a, 0u, operation) &&
                              values[row * 4u + 3u][lane] == comparison_reference(0u, a, operation),
                          "strict floating comparison changed IEEE ordering, zero equivalence or NaN handling");
                }
        }
    }
}

void constant_bound_comparisons(const Device &device) {
    constexpr std::array<std::uint32_t, 20> patterns{0u,          0x80000000u, 1u,          0x80000001u, 0x007fffffu,
                                                     0x807fffffu, 0x00800000u, 0x80800000u, 0x3f000000u, 0xbf000000u,
                                                     0x3f800000u, 0xbf800000u, 0x7f7fffffu, 0xff7fffffu, 0x7f800000u,
                                                     0xff800000u, 0x7fc12345u, 0xffc12345u, 0x7f800001u, 0xff800001u};
    constexpr std::array<std::uint32_t, 22> bounds{
        0x00800000u, 0x80800000u, 0x00800001u, 0x80800001u, 0x3f000000u, 0xbf000000u, 0x3f800000u, 0xbf800000u,
        0x7f7fffffu, 0xff7fffffu, 0x7f800000u, 0xff800000u, 0u,          0x80000000u, 1u,          0x80000001u,
        0x007fffffu, 0x807fffffu, 0x7fc12345u, 0xffc12345u, 0x7f800001u, 0xff800001u};
    std::array<float, patterns.size()> inputs{};
    for (std::size_t i = 0; i != patterns.size(); ++i) inputs[i] = std::bit_cast<float>(patterns[i]);
    const auto input = require(device.create_buffer<float>(inputs));
    constexpr unsigned stride = static_cast<unsigned>(bounds.size()) * 12u;
    Kernel1D kernel = [&](BufferWrite<std::uint32_t> output) {
        const auto index = dispatch_id().x;
        const auto dynamic = input->read(index);
        for (unsigned bound = 0; bound != bounds.size(); ++bound) {
            const auto literal = Float{std::bit_cast<float>(bounds[bound])};
            for (unsigned order = 0; order != 2; ++order) {
                const auto x = order ? literal : dynamic, y = order ? dynamic : literal;
                const auto base = index * stride + bound * 12u + order * 6u;
                output.write(base, cast<std::uint32_t>(x == y));
                output.write(base + 1u, cast<std::uint32_t>(x != y));
                output.write(base + 2u, cast<std::uint32_t>(x < y));
                output.write(base + 3u, cast<std::uint32_t>(x <= y));
                output.write(base + 4u, cast<std::uint32_t>(x > y));
                output.write(base + 5u, cast<std::uint32_t>(x >= y));
            }
        }
    };
    for (const bool optimize : {false, true}) {
        const auto pipeline = require(device.compile(kernel, {.optimize_ir = optimize}));
        auto output = device.create_buffer<std::uint32_t>(patterns.size() * stride);
        CommandEncoder commands;
        require(commands.dispatch(pipeline(output), static_cast<std::uint32_t>(patterns.size())));
        require(require(device.submit(std::move(commands))).wait());
        const auto values = require(output.download());
        for (unsigned row = 0; row != patterns.size(); ++row)
            for (unsigned bound = 0; bound != bounds.size(); ++bound)
                for (unsigned order = 0; order != 2; ++order)
                    for (unsigned operation = 0; operation != 6; ++operation) {
                        const auto a = order ? bounds[bound] : patterns[row];
                        const auto b = order ? patterns[row] : bounds[bound];
                        check(values[row * stride + bound * 12u + order * 6u + operation] ==
                                  comparison_reference(a, b, operation),
                              "literal-bound comparison changed IEEE ordering");
                    }
    }
#if defined(RUNES_TEST_MSL) || defined(RUNES_TEST_SPIRV)
    for (const auto word : bounds) {
        Kernel1D predicate = [word](BufferRead<float> values, BufferWrite<std::uint32_t> output) {
            output.write(0u, cast<std::uint32_t>(values.read(0u) < Float{std::bit_cast<float>(word)}));
        };
        const auto magnitude = word & 0x7fffffffu;
        const bool eligible = magnitude >= 0x00800000u && magnitude <= 0x7f800000u;
#ifdef RUNES_TEST_MSL
        const auto msl = require(codegen::compile_msl(runes::tests::executable(predicate))).source;
        check((msl.find("0x7fffffffu") == std::string::npos) == eligible,
              "MSL literal-bound shortcut eligibility is incorrect");
#endif
#ifdef RUNES_TEST_SPIRV
        const auto spirv = require(codegen::compile_spirv(runes::tests::executable(predicate))).assembly;
        check((spirv.find("OpFOrdLessThan ") != std::string::npos) == eligible,
              "SPIR-V literal-bound shortcut eligibility is incorrect");
#endif
    }
#endif
}

} // namespace

int main(int argc, char **argv) {
    try {
        auto result = runes::tests::create_device(argc > 1 ? argv[1] : "");
#ifdef RUNES_TEST_CPU
        struct TemporaryCache {
            std::filesystem::path path;
            ~TemporaryCache() {
                if (!path.empty()) {
                    std::error_code ignored;
                    std::filesystem::remove_all(path, ignored);
                }
            }
        } cache;
        if (argc > 1 && std::string_view{argv[1]} == "--cpu") {
            cache.path = std::filesystem::temp_directory_path() /
                         ("runes-immutable-cache-" +
                          std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
            check(std::filesystem::create_directory(cache.path), "could not create isolated CPU cache");
            result = cpu::create_device({.worker_threads = 4, .cache_directory = cache.path});
        }
#endif
        if (!result && result.error().code == ErrorCode::backend_unavailable) return 77;
        auto device = require(std::move(result));
        std::cout << "immutable storage\n" << std::flush;
        storage(device);
        storage_policy(device);
        std::cout << "immutable captures and cache\n" << std::flush;
        captures_and_cache(device);
        cache_resource_ownership(device);
        std::cout << "immutable specialization bindings\n" << std::flush;
        specialization_bindings(device);
        std::cout << "immutable write guards\n" << std::flush;
        write_guards(device);
        std::cout << "immutable floating specialization\n" << std::flush;
        floating_specialization(device);
        subnormal_specialization(device);
        floating_comparisons(device);
        constant_bound_comparisons(device);
        std::cout << "immutable buffer tests passed\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
