#include "backend_device.hpp"
#include <runes/codegen/msl.hpp>
#ifdef RUNES_TEST_NATIVE_INTEROP
#include <runes/interop/detail/access.hpp>
#endif
#ifdef RUNES_TEST_VULKAN_INTEROP
#include <runes/interop/vulkan.hpp>
#endif
#ifdef RUNES_TEST_METAL_INTEROP
#include <runes/interop/metal.hpp>
#endif

#include <array>
#include <bit>
#include <cstring>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <limits>
#include <stdexcept>
#ifdef RUNES_TEST_VULKAN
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
    require(encoder.dispatch(std::move(kernel), 1u, 1u));
    require(require(device.submit(std::move(encoder))).wait());
}
template <typename T>
concept HostWrite = requires(T value) { value.write(0u, 1.f); };
template <typename T>
concept HostUpload = requires(T value, std::span<const float> data) { value.upload(data); };
template <typename T>
concept CapturedWrite = requires(T value) { value->write(0u, 1.f); };
template <typename T>
concept CapturedAtomic = requires(T value) { value->atomic_fetch_add(0u, 1u); };
static_assert(!HostWrite<ImmutableBuffer<float>> && !HostUpload<ImmutableBuffer<float>>);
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
    check(!values.read(3), "host out-of-bounds immutable read accepted");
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
    auto bytes = require(rd::download_buffer(packed.state(), 0, sizeof(vector)));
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
    bytes = require(rd::download_buffer(matrices.state(), 0, sizeof(matrix)));
    for (unsigned c = 0; c < 3; ++c)
        for (unsigned i = 12; i < 16; ++i) check(bytes[c * 16 + i] == std::byte{0}, "matrix padding not canonicalized");

    auto target = device.create_buffer<float>(3);
    CommandEncoder encoder;
    require(encoder.copy<float>(values, target, 3));
    auto readback = require(encoder.download(values));
    require(require(device.submit(std::move(encoder))).wait());
    check(require(target.read(0)) == 1.f && require(readback.wait())[0] == 1.f, "immutable read transfer failed");
    Kernel1D host_read = [values] { (void)values.read(0); };
    check(host_read.build_error().has_value(), "host read allowed during recording");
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
    check(require(large.read(words.size() - 1)) == words.back(), "opaque large storage changed payload");

    const std::array small_words{0x80000000u, 0x7fc12345u};
    const auto opaque = require(device.create_immutable_buffer<unsigned>(small_words, ImmutableBufferPolicy::opaque));
    check(opaque.state()->is_immutable() && !opaque.state()->has_immutable_contents() &&
              opaque.state()->immutable_words().empty(), "explicit opaque policy retained facts");
    auto output = device.create_buffer<uint4>(1);
    Kernel1D kernel = [large, opaque](BufferWrite<uint4> out) {
        out.write(0u, make_uint4(large->read(0u), large->read((1u << 20) - 1u),
                                 opaque->read(0u), opaque->read(1u)));
    };
    for (const bool optimized : {false, true}) {
        const auto pipeline = require(device.compile(kernel, {.optimize_ir = optimized}));
        run(device, pipeline(output));
        check(require(output.read(0)) == uint4{words.front(), words.back(), small_words[0], small_words[1]},
              "opaque reads changed payload bits");
    }
    rejected(rd::upload_buffer(opaque.state(), std::as_bytes(std::span{small_words})));
}

class WriteExtension final : public rd::ExtensionCommand {
    std::shared_ptr<rd::BufferState> _state;

  public:
    explicit WriteExtension(std::shared_ptr<rd::BufferState> state) : _state{std::move(state)} {}
    std::vector<rd::ResourceUsage> resource_usages() const override {
        return {{_state, ir::Access::read}, {_state, ir::Access::write}};
    }
    std::expected<void, Error> validate(DeviceId) const override { return {}; }
    std::expected<void, Error> encode(const rd::NativeCommandContext &) const override {
        throw std::runtime_error{"immutable write extension reached backend"};
    }
};

void write_guards(const Device &device) {
    const std::array data{23.f};
    auto fixed = require(device.create_immutable_buffer<float>(data));
    auto ordinary = require(device.create_buffer<float>(data));
    rejected(rd::upload_buffer(fixed.state(), std::as_bytes(std::span{data})));
    auto raw_submit = [&](rd::RecordedCommand command) {
        rd::CommandList list;
        list.commands.push_back(std::move(command));
        // Supplied usage metadata cannot hide writes from validation.
        list.usages.push_back({{fixed.state(), ir::Access::read}});
        return rd::submit_commands(device.implementation(), require(device.implementation()->default_stream()),
                                   std::move(list));
    };
    rejected(raw_submit(rd::BufferCopyCommand{ordinary.state(), fixed.state(), 0, 0, 1}));
    rejected(raw_submit(rd::BufferCopyCommand{fixed.state(), fixed.state(), 0, 0, 1}));
    rd::CommandList direct;
    direct.commands.push_back(rd::BufferCopyCommand{ordinary.state(), fixed.state(), 0, 0, 1});
    rejected(require(device.implementation()->default_stream())->enqueue(std::move(direct)));
    Kernel1D writer = [](BufferWrite<float> target) { target.write(0u, 99.f); };
    auto native_pipeline =
        require(device.implementation()->compile(std::make_shared<ir::Function>(writer.ir_function()), {}));
    rejected(raw_submit(
        rd::DispatchCommand{native_pipeline, {fixed.binding()}, DispatchSize::one(1), ThreadgroupSize::one(1)}));
    auto pipeline = require(device.compile(require(RecordedKernel::create(writer.ir_function()))));
    std::array bindings{fixed.binding()};
    CommandEncoder forged;
    rejected(forged.dispatch(require(pipeline.bind(bindings)), 1u, 1u));
    CommandEncoder extension;
    require(extension.append_extension(std::make_shared<WriteExtension>(fixed.state())));
    rejected(device.submit(std::move(extension)));
    bool reset_rejected = false;
    try {
        rd::initialize_resource(*fixed.state(), {ir::type_of<float>(), sizeof(float), 1}, device.implementation());
    } catch (const std::logic_error &) {
        reset_rejected = true;
    }
    check(reset_rejected, "immutable resource descriptor could be reinitialized");
    check(fixed.state()->native_handle() == nullptr, "immutable storage exposed a writable native handle");
#ifdef RUNES_TEST_NATIVE_INTEROP
    rejected(rd::InteropAccess::make_use(fixed.state(), ir::type_of<float>(), ir::Access::read));
    rejected(rd::InteropAccess::make_use(fixed.state(), ir::type_of<float>(), ir::Access::write));
    rejected(rd::InteropAccess::wrap_buffer<float>(fixed.state()));
#endif
#ifdef RUNES_TEST_VULKAN_INTEROP
    if (device.implementation()->kind() == rd::BackendKind::vulkan)
        rejected(vulkan::interop::detail::export_buffer_state(require(vulkan::interop::open(device)), fixed.state(),
                                                              ir::type_of<float>()));
#endif
#ifdef RUNES_TEST_METAL_INTEROP
    if (device.implementation()->kind() == rd::BackendKind::metal)
        rejected(metal::interop::detail::export_buffer_state(require(metal::interop::open(device)), fixed.state(),
                                                             ir::type_of<float>()));
#endif
    check(require(fixed.read(0)) == 23.f, "a rejected operation changed immutable data");

    Kernel1D forged_capture = [fixed] {
        rd::capture_buffer<float, ir::Access::write>(fixed.binding(), SourceLocation::current()).write(0u, 0.f);
    };
    check(forged_capture.build_error().has_value(), "forged writable immutable capture accepted");
}
void capture_lifetime(const Device &device) {
    auto output = device.create_buffer<float>(1);
    auto pipeline = [&] {
        const std::array data{17.f};
        const auto input = require(device.create_immutable_buffer<float>(data));
        Kernel1D kernel = [input](BufferWrite<float> out) { out.write(0u, input->read(0u) + 2.f); };
        return require(device.compile(kernel));
    }();
    run(device, pipeline(output));
    check(require(output.read(0)) == 19.f, "immutable capture did not retain its lifetime");
    const std::array data{11.f};
    const auto input = require(device.create_immutable_buffer<float>(data));
    Kernel1D formal = [](BufferRead<float> in, BufferWrite<float> out) { out.write(0u, in.read(0u)); };
    run(device, require(device.compile(formal))(input, output));
    check(require(output.read(0)) == 11.f, "immutable formal binding failed");
    Callable<float(BufferRead<float>)> read = [](BufferRead<float> in) { return in.read(0u); };
    Kernel1D callable = [input, read](BufferWrite<float> out) { out.write(0u, read(input)); };
    run(device, require(device.compile(callable))(output));
    check(require(output.read(0)) == 11.f, "immutable callable binding failed");
}
} // namespace
int main(int argc, char **argv) {
    try {
        auto result = tests::create_device(argc > 1 ? argv[1] : "");
        if (!result && result.error().code == ErrorCode::backend_unavailable) return 77;
        const auto device = require(std::move(result));
        storage(device);
        storage_policy(device);
        write_guards(device);
        capture_lifetime(device);
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
