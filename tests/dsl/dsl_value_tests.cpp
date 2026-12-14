#include "../common/recording.hpp"
#include "../common/backend_device.hpp"
#ifdef RUNES_TEST_MSL
#include <runes/codegen/msl.hpp>
#endif
#ifdef RUNES_TEST_SPIRV
#include <runes/codegen/spirv.hpp>
#endif
#include <array>
#include <iostream>
#include <optional>
#include <type_traits>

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
void recording_contracts() {
    static_assert(std::is_copy_constructible_v<Value<float>> && std::is_move_constructible_v<Value<float>>);
    static_assert(!std::is_copy_assignable_v<Value<float>> && !std::is_move_assignable_v<Value<float>>);
    static_assert(!std::is_copy_constructible_v<Var<float>> && std::is_copy_assignable_v<Var<float>>);
    static_assert(std::is_nothrow_move_constructible_v<Var<float>> && std::is_move_assignable_v<Var<float>>);
    static_assert(std::is_convertible_v<Var<float>, Float>);
    static_assert(!std::is_constructible_v<Float, dsl::detail::Recorder &, ir::NodeId>);
    static_assert(!std::is_constructible_v<Var<float>, dsl::detail::Recorder &, ir::NodeId>);
    Kernel1D kernel = [] {
        Var<std::uint32_t> storage = 3u;
        const auto snapshot = storage.load();
        auto &builder = dsl::detail::Recorder::current();
        const auto nodes = builder.function().nodes.size();
        const auto statements = builder.function().block(builder.current_block()).statements.size();
        auto copied = snapshot;
        const auto moved_value = std::move(copied);
        Var<std::uint32_t> moved_storage = std::move(storage);
        check(builder.function().nodes.size() == nodes &&
                  builder.function().block(builder.current_block()).statements.size() == statements,
              "Value copy/move or Var move recorded IR");
        check(snapshot.node() == moved_value.node(), "Value copy/move lost the snapshot identity");
        bool moved_from_rejected = false;
        try {
            (void)storage.load();
        } catch (const std::exception &) {
            moved_from_rejected = true;
        }
        check(moved_from_rejected, "moved Var retained a mutable alias");
        moved_storage.store(7u);
        Var<std::uint32_t> replacement = std::move(moved_storage);
        (void)replacement.load();
    };
    check(!kernel.build_error(), "immutable Value / move-only Var recording contract failed");
}
void values(Device &device) {
    static_assert(std::same_as<decltype(std::declval<UInt>() + 1u), UInt>);
    static_assert(!std::is_copy_assignable_v<Value<float>>);
    Kernel1D kernel = [](BufferReadWrite<std::uint32_t> memory, BufferWrite<std::uint32_t> out) {
        set_block_size(1);
        Var<std::uint32_t> x = 1u;
        Var<std::uint32_t> y = x.load() + 1u;
        x.store(5u);
        out.write(def(0u), y.load());
        y.store(y.load() + (1u));
        out.write(def(1u), y.load());

        Var<std::uint32_t> a = 1u;
        Var<std::uint32_t> b = a.load();
        b.store(2u);
        out.write(def(2u), a.load());
        Var<std::uint32_t> &alias = a;
        alias.store(4u);
        out.write(def(3u), a.load());
        const UInt &source = a.load();
        UInt c = source;
        Var<std::uint32_t> d = 0u;
        d.store(source);
        UInt e = std::move(a.load());
        Var<std::uint32_t> f = 0u;
        f.store(std::move(a.load()));
        a.store(9u);
        out.write(def(4u), c + d.load() + e + f.load());
        a.store(a.load());
        out.write(def(5u), a.load());

        Value<std::uint32_t> view = x.load();
        auto saved = snapshot(view);
        x.store(7u);
        out.write(def(6u), view);
        out.write(def(7u), saved);
        auto fields = make_struct(x.load(), x.load() + 1u);
        x.store(20u);
        out.write(def(8u), fields.get<0>() + fields.get<1>());

        memory.write(def(0u), 10u);
        auto old = memory.read(0u);
        memory.write(def(0u), 12u);
        out.write(def(9u), old);
        auto previous = memory.atomic_fetch_add(def(0u), 3u);
        out.write(def(10u), previous + previous);
        out.write(def(11u), memory.read(0u));

        Array<std::uint32_t, 1> local;
        local.write(def(0u), 3u);
        auto local_old = local.read(def(0u));
        local.write(def(0u), 4u);
        out.write(def(12u), local_old);
        ThreadgroupArray<std::uint32_t, 1> shared;
        shared.write(def(0u), 5u);
        threadgroup_barrier();
        auto shared_old = shared.read(def(0u));
        shared.write(def(0u), 6u);
        out.write(def(13u), shared_old);

        Var<runes::float4> vector = float4{1, 2, 3, 4};
        auto component = dsl::extract<1>(vector.load());
        vector.store(float4{5, 6, 7, 8});
        out.write(def(14u), cast<std::uint32_t>(component));
        auto modify = [](UInt input) {
            Var<std::uint32_t> value = input;
            value.store(value.load() + 3u);
            return value.load();
        };
        auto modified = modify(a.load());
        out.write(def(15u), a.load() + modified);
    };
    if (kernel.build_error()) {
        throw std::runtime_error{kernel.build_error()->describe()};
    }
#ifdef RUNES_TEST_MSL
    require(codegen::compile_msl(runes::tests::executable(kernel)));
#endif
#ifdef RUNES_TEST_SPIRV
    require(codegen::compile_spirv(runes::tests::executable(kernel)));
#endif
    auto memory = device.create_buffer<std::uint32_t>(1);
    auto output = device.create_buffer<std::uint32_t>(16);
    auto pipeline = require(device.compile(kernel));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(memory, output), 1u));
    require(require(device.submit(std::move(commands))).wait());
    check(require(output.download()) ==
              std::vector<std::uint32_t>{2, 3, 1, 4, 16, 9, 5, 5, 15, 10, 24, 15, 3, 5, 2, 21},
          "DSL immutable snapshots, explicit stores, aggregate/read/atomic semantics changed");
}
void recording_lifetime() {
    std::optional<Value<std::uint32_t>> escaped;
    Kernel1D first = [&escaped] {
        UInt value = 3u;
        escaped.emplace(value);
    };
    check(!first.build_error(), "first recording failed");
    Kernel1D second = [&escaped](BufferWrite<std::uint32_t> out) { out.write(def(0u), *escaped); };
    check(second.build_error().has_value(), "cross-recording expression was accepted");
    bool rejected = false;
    try {
        (void)escaped->node();
    } catch (const std::exception &) {
        rejected = true;
    }
    check(rejected, "expression was usable outside recording");
    std::optional<Array<std::uint32_t, 1>> private_array;
    std::optional<ThreadgroupArray<std::uint32_t, 1>> shared_array;
    Kernel1D arrays = [&] {
        private_array.emplace();
        shared_array.emplace();
    };
    check(!arrays.build_error(), "array recording failed");
    Kernel1D escaped_private = [&] { (void)private_array->read(def(0u)); };
    Kernel1D escaped_shared = [&] { shared_array->write(def(0u), 1u); };
    check(escaped_private.build_error() && escaped_shared.build_error(),
          "array was usable in another recording context");
}
} // namespace
int main(int argc, char **argv) {
    try {
        auto device = tests::create_device(argc > 1 ? argv[1] : "");
        if (!device) {
            std::cerr << device.error().describe() << '\n';
            return device.error().code == ErrorCode::backend_unavailable ? 77 : 1;
        }
        recording_contracts();
        recording_lifetime();
        values(*device);
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
