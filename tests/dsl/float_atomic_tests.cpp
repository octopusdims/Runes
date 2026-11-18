#include "../common/recording.hpp"
#include "../common/backend_device.hpp"
#ifdef RUNES_TEST_MSL
#include <runes/codegen/msl.hpp>
#endif
#include <runes/runtime/compute_features.hpp>
#include <runes/ir/passes/pipeline.hpp>
#ifdef RUNES_TEST_SPIRV
#include <runes/codegen/spirv.hpp>
#endif

#include <algorithm>
#include <array>
#include <iostream>
#include <stdexcept>

using namespace runes;
namespace {
template <class T> T take(std::expected<T, Error> result) {
    if (!result) throw std::runtime_error(result.error().describe());
    return std::move(*result);
}
void take(std::expected<void, Error> result) {
    if (!result) throw std::runtime_error(result.error().describe());
}
void check(bool value, const char *message) {
    if (!value) throw std::runtime_error(message);
}
template <class T>
concept FloatAtomic = requires(const T &buffer) { buffer.atomic_fetch_add(0u, 1.f); };
static_assert(FloatAtomic<BufferReadWrite<float>>);
static_assert(!FloatAtomic<BufferRead<float>>);
static_assert(!FloatAtomic<BufferWrite<float>>);
static_assert(!FloatAtomic<BufferReadWrite<float2>>);

auto simple_atomic() {
    return Kernel1D{[](BufferReadWrite<float> counter) { (void)counter.atomic_fetch_add(0u, 1.f); }};
}

void contracts() {
    auto kernel = simple_atomic();
    check(!kernel.build_error(), "float atomic recording failed");
    take(ir::validate(runes::tests::executable(kernel)));
    const auto &source = runes::tests::executable(kernel);
    const auto found = std::find_if(source.nodes.begin(), source.nodes.end(),
                                    [](const auto &node) { return node.kind == ir::NodeKind::atomic_fetch_add; });
    check(found != source.nodes.end(), "float atomic node missing");
    const auto atomic_id = found->id;
    auto invalid = source;
    invalid.parameters[0].access = runes::ResourceAccess::read;
    auto readonly = ir::validate(invalid);
    check(!readonly && readonly.error().node_id == atomic_id, "read-only float atomic accepted");
    invalid = source;
    invalid.node(atomic_id).type = runes::type_of<float2>();
    check(!ir::validate(invalid), "vector float atomic accepted");
    invalid = source;
    invalid.node(atomic_id).type = runes::type_of<std::uint32_t>();
    check(!ir::validate(invalid), "mismatched atomic result accepted");
    invalid = source;
    invalid.parameters[0].element_type = runes::type_of<std::uint32_t>();
    check(!ir::validate(invalid), "mismatched float atomic buffer accepted");
    invalid = source;
    invalid.entry = runes::EntryKind::fragment;
    invalid.dimensions = 0;
    auto raster = ir::validate(invalid);
    check(!raster && raster.error().code == ErrorCode::unsupported && raster.error().node_id == atomic_id &&
              !raster.error().location.file.empty(),
          "float atomic raster scope was not diagnosed at its source");

#ifdef RUNES_TEST_MSL
    const auto msl = take(codegen::compile_msl(source));
    check(msl.uses_float_atomic_add && msl.source.find("atomic_float") != std::string::npos,
          "float atomic MSL capability marker or type missing");
#endif
#if defined(RUNES_TEST_MSL) || defined(RUNES_TEST_SPIRV)
    Kernel1D ordinary = [](BufferRead<float> input, BufferWrite<float> output) {
        output.write(dispatch_id().x, input.read(dispatch_id().x) + 1.f);
    };
#endif
#ifdef RUNES_TEST_MSL
    check(!take(codegen::compile_msl(runes::tests::executable(ordinary))).uses_float_atomic_add,
          "ordinary MSL kernel gained an optional atomic feature requirement");
#endif
#ifdef RUNES_TEST_SPIRV
    const auto spirv = take(codegen::compile_spirv(source));
    check(spirv.uses_float_atomic_add && spirv.assembly.find("OpAtomicFAddEXT") != std::string::npos,
          "float atomic SPIR-V capability marker or instruction missing");
    check(!take(codegen::compile_spirv(runes::tests::executable(ordinary))).uses_float_atomic_add,
          "ordinary SPIR-V kernel gained an optional atomic feature requirement");
#endif
}

void contention(Device &device) {
    constexpr std::uint32_t count = 1003; // A partial final workgroup is intentional.
    Kernel1D ticket = [](BufferReadWrite<float> counter, BufferWrite<float2> output) {
        const auto previous = counter.atomic_fetch_add(0u, 1.f);
        // Both consumers must observe the same anchored old-value snapshot.
        output.write(dispatch_id().x, make_float2(previous, previous));
    };
    for (bool optimize : {false, true}) {
        auto counter = device.create_buffer<float>(1);
        auto output = device.create_buffer<float2>(count);
        auto pipeline = take(device.compile(ticket, CompileOptions{.optimize_ir = optimize}));
        CommandEncoder commands;
        take(commands.dispatch(pipeline(counter, output), count, 64));
        take(take(device.submit(std::move(commands))).wait());
        check(take(counter.download())[0] == float(count), "float atomic contention lost an update");
        const auto values = take(output.download());
        std::vector<float> tickets;
        for (auto value : values) {
            check(value[0] == value[1], "using an atomic result twice duplicated its effect");
            tickets.push_back(value[0]);
        }
        std::sort(tickets.begin(), tickets.end());
        for (unsigned i = 0; i < count; ++i)
            check(tickets[i] == float(i), "float atomic old values are not unique tickets");
    }
}

void control_and_callable(Device &device) {
    Callable<float(BufferReadWrite<float>, float)> add = [](BufferReadWrite<float> counter, Float value) {
        return counter.atomic_fetch_add(0u, value);
    };
    Kernel1D kernel = [add](BufferReadWrite<float> counter) {
        const auto id = dispatch_id().x;
        if_(id % 2u != 0u, [] { return_(); });
        for_(id % 5u, [&](auto j) {
            if_(j == 1u, [] { continue_(); });
            if_(j == 3u, [] { break_(); });
            (void)add(counter, .5f);
        });
        if_(id == 999999u, [&] { (void)counter.atomic_fetch_add(0u, 100000.f); });
    };
    float expected = 0;
    for (unsigned i = 0; i < 259; ++i) {
        if (i % 2) continue;
        for (unsigned j = 0; j < i % 5; ++j) {
            if (j == 1) continue;
            if (j == 3) break;
            expected += .5f;
        }
    }
    for (bool optimize : {false, true}) {
        auto counter = device.create_buffer<float>(1);
        auto pipeline = take(device.compile(kernel, CompileOptions{.optimize_ir = optimize}));
        CommandEncoder commands;
        take(commands.dispatch(pipeline(counter), 259, 64));
        take(take(device.submit(std::move(commands))).wait());
        check(take(counter.download())[0] == expected, "divergent float atomic control flow is incorrect");
    }
}

void typed_storage_and_dependencies(Device &device) {
    // Only one invocation: ordinary and atomic accesses are sequenced, with no
    // concurrent non-atomic alias. This also checks Vulkan's typed float buffer.
    Kernel1D mixed = [](BufferReadWrite<float> memory, BufferWrite<float> observed, BufferRead<float> input,
                        Uniform<float> increment, BufferReadWrite<std::uint32_t> integer_counter) {
        memory.write(2u, input.read(0u));
        const auto first = memory.atomic_fetch_add(2u, increment.value());
        const auto middle = memory.read(2u);
        const auto second = memory.atomic_fetch_add(2u, -.25f);
        observed.write(0u, first);
        observed.write(1u, middle);
        observed.write(2u, second);
        observed.write(3u, memory.read(2u));
        (void)integer_counter.atomic_fetch_add(0u, 7u);
    };
    auto observed = device.create_buffer<float>(4);
    auto copied = device.create_buffer<float>(4);
    auto integer_counter = device.create_buffer<std::uint32_t>(1);
    auto first_stream = take(device.create_stream());
    auto second_stream = take(device.create_stream());
    CommandEncoder first, second;
    std::weak_ptr<rhi::BufferState> retained;
    {
        auto counter = device.create_buffer<float>(4);
        retained = counter.state();
        const std::array<float, 4> initial{-7.f, 2.f, 3.f, 8.5f};
        take(first.upload(counter, std::span<const float>{initial}));
        auto pipeline = take(device.compile(mixed));
        const std::array<float, 1> source{-1.25f};
        auto input = take(device.create_buffer<float>(std::span{source}));
        auto increment = device.create_uniform(.5f);
        take(first.dispatch(pipeline(counter, observed, input, increment, integer_counter), 1, 64));
        // Captured resources and explicit arguments share exactly the same
        // atomic semantics, binding lifetime, and normal dependency tracker.
        Kernel1D captured = [counter] { (void)counter->atomic_fetch_add(2u, .25f); };
        auto captured_pipeline = take(device.compile(captured));
        take(first.dispatch(captured_pipeline(), 5, 64));
        check(first.dependency_count() == 2, "float atomic dispatch dependencies were not tracked");
        take(second.copy(counter, copied, 4));
    }
    check(!retained.expired(), "encoded float atomics did not retain their captured buffer");
    auto submitted = take(first_stream.submit(std::move(first)));
    take(second_stream.wait(submitted.event()));
    take(take(second_stream.submit(std::move(second))).wait());
    check(take(observed.download()) == std::vector<float>({-1.25f, -.75f, -.75f, -1.f}),
          "ordinary/atomic accesses to the same float buffer changed values");
    check(take(copied.download()) == std::vector<float>({-7.f, 2.f, .25f, 8.5f}),
          "float atomic element index, sentinel storage or cross-stream dependency failed");
    check(take(integer_counter.download())[0] == 7u, "integer and float atomics could not coexist");
}

void barrier_snapshot(Device &device) {
    Kernel1D kernel = [](BufferReadWrite<float> counter, BufferWrite<float2> output) {
        const auto previous = counter.atomic_fetch_add(0u, .5f);
        threadgroup_barrier();
        const auto next = counter.atomic_fetch_add(0u, .5f);
        output.write(dispatch_id().x, make_float2(previous, next));
    };
    auto counter = device.create_buffer<float>(1);
    auto output = device.create_buffer<float2>(64);
    auto pipeline = take(device.compile(kernel));
    CommandEncoder commands;
    take(commands.dispatch(pipeline(counter, output), 64, 64));
    take(take(device.submit(std::move(commands))).wait());
    check(take(counter.download())[0] == 64.f, "float atomic effects failed across barrier");
    std::vector<float> before, after;
    for (auto value : take(output.download())) {
        before.push_back(value[0]);
        after.push_back(value[1]);
    }
    std::sort(before.begin(), before.end());
    std::sort(after.begin(), after.end());
    for (unsigned i = 0; i < 64; ++i)
        check(before[i] == float(i) * .5f && after[i] == 32.f + float(i) * .5f,
              "float atomic old-value state did not survive the barrier");
}
} // namespace

int main(int argc, char **argv) {
    try {
        contracts();
        const std::string_view backend = argc > 1 ? argv[1] : "";
        auto created = tests::create_device(backend);
        if (!created) {
            std::cerr << created.error().describe() << '\n';
            return created.error().code == ErrorCode::backend_unavailable ? 77 : 1;
        }
        auto device = std::move(*created);
#ifdef RUNES_TEST_VULKAN
        if (backend == "--vulkan") {
            auto disabled = device.compile(simple_atomic());
            check(!disabled && disabled.error().code == ErrorCode::unsupported,
                  "default Vulkan device accepted optional float atomics");
            vulkan::DeviceOptions options{.validation = std::getenv("RUNES_VULKAN_VALIDATION") != nullptr,
                                          .enable_optional_compute_features = true};
            if (const auto *requested = std::getenv("RUNES_VULKAN_DEVICE")) {
                const std::string_view value{requested};
                std::uint32_t index{};
                const auto parsed = std::from_chars(value.data(), value.data() + value.size(), index);
                check(parsed.ec == std::errc{} && parsed.ptr == value.data() + value.size(), "bad device index");
                options.device_index = index;
            }
            device = take(vulkan::create_device(options));
        }
#endif
        if (backend == "--vulkan" || backend == "--metal") {
            const auto features = take(query_compute_features(device));
            const auto atomic = features.atomics.buffer_f32_add;
            if (!atomic.enabled || !atomic.lowered) {
                auto absent = device.compile(simple_atomic());
                check(!absent && absent.error().code == ErrorCode::unsupported,
                      "unsupported float atomic device compiled the operation");
                std::cout << "float atomic capability unavailable; rejection verified\n";
                return 0;
            }
            check(atomic.known && atomic.supported, "enabled float atomic capability is not known supported");
        }
        contention(device);
        control_and_callable(device);
        typed_storage_and_dependencies(device);
        barrier_snapshot(device);
        std::cout << "float atomic reference/native execution passed\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
