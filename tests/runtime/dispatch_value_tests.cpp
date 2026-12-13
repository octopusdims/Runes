#include "../common/backend_device.hpp"
#include <array>
#include <iostream>
#include <stdexcept>

using namespace runes;

struct Source {
    ReadBuffer<unsigned> input;
    unsigned bias;
};
RUNES_BINDING_GROUP(Source, input, bias);

struct Pass {
    Source source;
    WriteBuffer<unsigned> output;
};
RUNES_BINDING_GROUP(Pass, source, output);

struct Settings {
    bool enabled;
    float3 weights;
    std::array<float, 33> curve;
};
RUNES_STRUCT(Settings, enabled, weights, curve);

namespace {
using Group = BindingGroup<Pass>;
using Shader = Shader1D<Group, UInt2, UInt>;
static_assert(std::is_invocable_v<Shader, Pass, uint2, unsigned>);
static_assert(!std::is_invocable_v<Shader, Source, uint2, unsigned>);
static_assert(!std::is_invocable_v<Shader, Pass, uint2, int>);
static_assert(!std::is_invocable_v<Shader, Pass, UniformValue<uint2>, unsigned>);
static_assert(std::is_convertible_v<ImmutableBuffer<unsigned>, ReadBuffer<unsigned>>);
static_assert(!std::is_convertible_v<ImmutableBuffer<unsigned>, WriteBuffer<unsigned>>);

template <typename T> T require(std::expected<T, Error> result) {
    if (!result) throw std::runtime_error{result.error().describe()};
    if constexpr (!std::is_void_v<T>) return std::move(*result);
}
void check(bool ok, const char *message) {
    if (!ok) throw std::runtime_error{message};
}

void grouped_dispatch(Device &device) {
    auto extra = require(device.create_buffer<unsigned>(std::array{5u}));
    Callable<unsigned(Group, unsigned)> read = [](Group pass, UInt i) {
        return pass.source.input.read(i) + pass.source.bias;
    };
    Kernel1D kernel = [read, extra](Group pass, UInt2 range, UInt iteration) {
        const auto i = dispatch_id().x;
        pass.output.write(range.x + i, read(pass, i) + range.y + iteration + extra->read(0u));
    };
    const Shader shader = require(device.compile(kernel));
    const auto &params = shader.prepared_ir()->parameters;
    check(params.size() == 6 && params[0].access == ResourceAccess::read &&
              params[1].kind == ParameterKind::value && params[2].access == ResourceAccess::write &&
              params[3].kind == ParameterKind::value && params[4].kind == ParameterKind::value &&
              params[5].kind == ParameterKind::buffer,
          "nested groups lost their access or capture order");

    auto output = device.create_buffer<unsigned>(6);
    CommandEncoder encoder;
    {
        auto input = require(device.create_immutable_buffer<unsigned>(std::array{1u, 2u, 3u}));
        Pass pass{{input, 10u}, output};
        auto range = uint2{0, 20};
        auto first = shader(pass, range, 30u);
        pass.source.bias = 1000;
        range = {1000, 0};
        require(encoder.dispatch(std::move(first), 3u));
    }
    {
        auto input = require(device.create_buffer<unsigned>(std::array{4u, 5u, 6u}));
        require(encoder.dispatch(shader(Pass{{input, 1u}, output}, uint2{3, 2}, 3u), 3u));
    }
    require(require(device.submit(std::move(encoder))).wait());
    check(require(output.download()) == std::vector<unsigned>{66, 67, 68, 15, 16, 17},
          "bindings did not snapshot at bind time or were shared across dispatches");
}

void large_values(Device &device) {
    Kernel1D kernel = [](Value<Settings> settings, Bool3 flags, Value<float3x3> matrix, Bool enabled,
                         BufferWrite<float> out) {
        if_(settings.enabled & enabled & !flags.x & flags.y & !flags.z, [&] {
            out.write(0u, settings.weights.z + settings.curve[32] + dsl::extract<2>(matrix).y);
        });
    };
    const auto shader = require(device.compile(kernel));
    Settings settings{true, {2.f, 3.f, 4.f}};
    settings.curve[32] = 7.f;
    float3x3 matrix{};
    matrix(1, 2) = 11.f;
    auto result = device.create_buffer<float>(1);
    CommandEncoder encoder;
    require(encoder.dispatch(shader(settings, bool3{false, true, false}, matrix, true, result), 1u));
    require(require(device.submit(std::move(encoder))).wait());
    check(require(result.download()).front() == 22.f, "dispatch values lost alignment, array or bool layout");
}

void named_and_raw_bindings(Device &device) {
    using Contract = ResourceContract<Resource<"pass", Group>, Resource<"amount", UInt>>;
    auto kernel = make_kernel<1, Contract>([](Resources<Contract> bindings) {
        const auto pass = bindings.get<"pass">();
        pass.output.write(0u, pass.source.input.read(0u) + pass.source.bias + bindings.get<"amount">());
    });
    auto pipe = require(device.compile(kernel));
    auto invalid_ast = kernel.ast_function();
    auto invalid_ir = *pipe.prepared_ir();
    invalid_ast.parameters.back().access = ResourceAccess::write;
    invalid_ir.parameters.back().access = ResourceAccess::read_write;
    check(!ast::validate(invalid_ast) && !ir::validate(invalid_ir), "writable dispatch values passed validation");
    auto input = require(device.create_buffer<unsigned>(std::array{1u}));
    auto output = device.create_buffer<unsigned>(1);
    auto bound = bind_resources<Contract>(bind<"amount">(4u), bind<"pass">(Pass{{input, 3u}, output}));
    CommandEncoder commands;
    require(commands.dispatch(pipe(bound), 1u));
    require(require(device.submit(std::move(commands))).wait());
    check(require(output.download()).front() == 8u, "named arguments were not reordered in flattened groups");

    auto recorded = require(Kernel::create(kernel.recording()));
    auto dynamic = require(device.compile(recorded));
    auto raw = std::move(bound).take_bindings();
    const auto valid = raw.back();
    auto reject = [&] {
        CommandEncoder invalid;
        auto result = invalid.dispatch(require(dynamic.bind(raw)), 1u);
        check(!result && result.error().code == ErrorCode::invalid_binding, "accepted malformed dispatch value");
        raw.back() = valid;
    };
    raw.back().value.pop_back();
    reject();
    raw.back().value_type = type_of<float>();
    reject();
    raw.back().buffer = output.state();
    reject();
}

template <typename F> void must_reject(F test) {
    try {
        test();
    } catch (const std::invalid_argument &) {
        return;
    }
    throw std::runtime_error{"unsafe capture rebinding was accepted"};
}

void detached_bindings(Device &device) {
    auto table = [](const auto &input, const auto &output) {
        BindingTable result;
        result.add(input);
        result.add(nullptr);
        result.add(input);
        result.add(output);
        return result;
    };
    std::weak_ptr<rhi::BufferState> original;
    auto detached = [&] {
        auto input = require(device.create_immutable_buffer<unsigned>(std::array{4u}));
        original = input.state();
        auto output = device.create_buffer<unsigned>(1);
        auto bindings = table(input, output);
        check(bindings.layout() == std::vector<std::size_t>{0, BindingTable::missing, 0, 3},
              "binding table lost missing slots or aliases");
        Kernel1D kernel = [input, output](UInt x) { output->write(0u, input->read(0u) + x); };
        auto specialized = require(device.compile(kernel));
        must_reject([&] { (void)UnboundShader{bindings, specialized}; });
        auto shader = require(device.compile(kernel, {.immutable_fact_bytes = 0}));
        must_reject([&] { (void)UnboundShader{BindingTable{}, shader}; });
        return UnboundShader{bindings, shader};
    }();
    check(original.expired(), "unbound shader retained the original resource");

    auto input = require(device.create_immutable_buffer<unsigned>(std::array{10u}));
    auto output = device.create_buffer<unsigned>(1);
    auto another = device.create_buffer<unsigned>(1);
    auto second = require(device.create_buffer<unsigned>(std::array{20u}));
    CommandEncoder encoder;
    require(encoder.dispatch(detached.bind(table(input, output))(3u), 1u));
    require(encoder.dispatch(detached.bind(table(second, another))(4u), 1u));
    require(require(device.submit(std::move(encoder))).wait());
    check(require(output.download_at(0)) == 13u && require(another.download_at(0)) == 24u,
          "detached shader read stale contents or rebound the wrong output");
    must_reject([&] { (void)detached.bind(table(input, input)); });
    must_reject([&] { (void)detached.bind(table(second, input)); });
    must_reject([&] { (void)detached.bind(table(Buffer<unsigned>{}, output)); });
    must_reject([&] { (void)detached.bind(table(device.create_buffer<float>(1), output)); });
    must_reject([&] { (void)detached.bind(table(device.create_uniform(1u), output)); });
    auto foreign = interpreter::create_device();
    must_reject([&] { (void)detached.bind(table(foreign.create_buffer<unsigned>(1), output)); });
}
} // namespace

int main(int argc, char **argv) {
    auto device = tests::create_device(argc > 1 ? argv[1] : "");
    if (!device) return 77;
    try {
        grouped_dispatch(*device);
        large_values(*device);
        named_and_raw_bindings(*device);
        detached_bindings(*device);
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
