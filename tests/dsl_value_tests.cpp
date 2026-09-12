#include "backend_device.hpp"
#include <runes/codegen/msl.hpp>
#ifdef RUNES_TEST_VULKAN
#include <runes/codegen/spirv.hpp>
#endif
#include <array>
#include <iostream>
#include <optional>
#include <type_traits>

using namespace runes;
namespace {
void check(bool value, const char *message) {
    if (!value) { throw std::runtime_error{message}; }
}
template<typename T> T require(std::expected<T, Error> value) {
    if (!value) { throw std::runtime_error{value.error().describe()}; }
    return std::move(*value);
}
void require(std::expected<void, Error> value) {
    if (!value) { throw std::runtime_error{value.error().describe()}; }
}
void values(Device &device) {
    static_assert(std::same_as<decltype(std::declval<UInt>() + 1u), UInt>);
    static_assert(!std::is_copy_assignable_v<Expr<float>>);
    Kernel1D kernel = [](BufferReadWrite<std::uint32_t> memory,
                          BufferWrite<std::uint32_t> out) {
        UInt x = 1u;
        auto y = x + 1u;
        x = 5u;
        out.write(def(0u), y);
        y += 1u;
        out.write(def(1u), y);

        UInt a = 1u;
        auto b = a;
        b = 2u;
        out.write(def(2u), a);
        auto &alias = a;
        alias = 4u;
        out.write(def(3u), a);
        const UInt &source = a;
        UInt c = source;
        UInt d = 0u;
        d = source;
        UInt e = std::move(a);
        UInt f = 0u;
        f = std::move(a);
        a = 9u;
        out.write(def(4u), c + d + e + f);
        a = a;
        out.write(def(5u), a);

        Expr<std::uint32_t> view = x;
        auto saved = def(view);
        x = 7u;
        out.write(def(6u), view);
        out.write(def(7u), saved);
        auto fields = make_struct(x, x + 1u);
        x = 20u;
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

        Float4 vector = float4{1, 2, 3, 4};
        auto component = dsl::extract<1>(vector);
        vector = float4{5, 6, 7, 8};
        out.write(def(14u), cast<std::uint32_t>(component));
        auto modify = [](UInt value) { value += 3u; return value; };
        auto modified = modify(a);
        out.write(def(15u), a + modified);
    };
    if (kernel.build_error()) { throw std::runtime_error{kernel.build_error()->describe()}; }
    require(codegen::compile_msl(kernel.ir_function()));
#ifdef RUNES_TEST_VULKAN
    require(codegen::compile_spirv(kernel.ir_function()));
#endif
    auto memory = device.create_buffer<std::uint32_t>(1);
    auto output = device.create_buffer<std::uint32_t>(16);
    auto pipeline = require(device.compile(kernel));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(memory, output), 1u, 1u));
    require(require(device.submit(std::move(commands))).wait());
    check(require(output.download()) == std::vector<std::uint32_t>{
        2, 3, 1, 4, 16, 9, 7, 5, 15, 10, 24, 15, 3, 5, 2, 21},
        "DSL value, copy, view, aggregate, read, or atomic semantics changed");
}
void recording_lifetime() {
    std::optional<Expr<std::uint32_t>> escaped;
    Kernel1D first = [&escaped] { UInt value = 3u; escaped.emplace(value); };
    check(!first.build_error(), "first recording failed");
    Kernel1D second = [&escaped](BufferWrite<std::uint32_t> out) {
        out.write(def(0u), *escaped);
    };
    check(second.build_error().has_value(), "cross-recording expression was accepted");
    bool rejected = false;
    try { (void)escaped->node(); } catch (const std::exception &) { rejected = true; }
    check(rejected, "expression was usable outside recording");
    std::optional<Array<std::uint32_t, 1>> private_array;
    std::optional<ThreadgroupArray<std::uint32_t, 1>> shared_array;
    Kernel1D arrays = [&] { private_array.emplace(); shared_array.emplace(); };
    check(!arrays.build_error(), "array recording failed");
    Kernel1D escaped_private = [&] { (void)private_array->read(def(0u)); };
    Kernel1D escaped_shared = [&] { shared_array->write(def(0u), 1u); };
    check(escaped_private.build_error() && escaped_shared.build_error(),
          "array was usable in another recording context");
}
}
int main(int argc, char **argv) {
    try {
        auto device = tests::create_device(argc > 1 ? argv[1] : "");
        if (!device) {
            std::cerr << device.error().describe() << '\n';
            return device.error().code == ErrorCode::backend_unavailable ? 77 : 1;
        }
        recording_lifetime();
        values(*device);
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
