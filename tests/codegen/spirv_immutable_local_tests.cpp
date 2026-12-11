#include "../common/recording.hpp"
#include <runes/runtime/diagnostics.hpp>
#include <runes/dsl.hpp>
#include <runes/codegen/spirv.hpp>
#include <runes/raytracing/capture.hpp>
#ifdef RUNES_TEST_VULKAN
#include <runes/backends/vulkan.hpp>
#endif

#include <array>
#include <bit>
#include <cstdlib>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <vector>

using namespace runes;
namespace {
void check(bool condition, const char *message) {
    if (!condition) throw std::runtime_error{message};
}
template <class T> T require(std::expected<T, Error> value) {
    if (!value) throw std::runtime_error{value.error().describe()};
    return std::move(*value);
}
void require(std::expected<void, Error> value) {
    if (!value) throw std::runtime_error{value.error().describe()};
}
std::size_t occurrences(std::string_view text, std::string_view token) {
    std::size_t count = 0, offset = 0;
    while ((offset = text.find(token, offset)) != std::string_view::npos) {
        ++count;
        offset += token.size();
    }
    return count;
}
std::size_t function_variables(std::string_view assembly) {
    std::istringstream lines{std::string{assembly}};
    std::size_t count = 0;
    for (std::string line; std::getline(lines, line);)
        if (line.find("OpVariable") != std::string::npos && line.find(" Function") != std::string::npos) ++count;
    return count;
}

auto ordered_kernel() {
    Callable<void(std::uint32_t &)> update = [](Var<std::uint32_t> &value) { value.store(value.load() + 5u); };
    return Kernel1D{[update](BufferReadWrite<std::uint32_t> memory, BufferWrite<std::uint32_t> out) {
        const auto id = dispatch_id().x;
        const auto base = id * 14u;
        const auto old = memory.read(id);
        memory.write(id, old + 1u);
        const auto previous = memory.atomic_fetch_add(id, 3u);
        out.write(base, old);
        out.write(base + 1u, previous);
        out.write(base + 2u, memory.read(id));

        Array<std::uint32_t, 1> storage;
        storage.write(0u, 13u);
        const auto before = storage.read(0u);
        storage.write(0u, 29u);
        out.write(base + 3u, before);

        Var<std::uint32_t> branch = 0u;
        if_else(
            id % 2u == 0u,
            [&] {
                const auto local = old + 7u;
                branch.store(local - old);
            },
            [&] {
                const auto local = old + 9u;
                branch.store(local - old);
            });
        out.write(base + 4u, branch.load());
        Var<std::uint32_t> sum = 0u;
        for_(4u, [&](UInt i) {
            const auto item = i * 2u;
            if_(i == 1u, [&] { continue_(); });
            sum.store(sum.load() + item);
        });
        Var<std::uint32_t> iteration = 0u;
        while_([&] { return iteration.load() < 4u; },
               [&] {
                   iteration.store(iteration.load() + 1u);
                   const auto item = iteration.load();
                   if_(item == 2u, [&] { continue_(); });
                   sum.store(sum.load() + item);
               });
        out.write(base + 5u, sum.load());

        Var<std::uint32_t> reference = 3u;
        const auto saved = reference.load();
        update(reference);
        out.write(base + 6u, saved);
        out.write(base + 7u, reference.load());
        // Bitcasts include signed zero, subnormals and NaN payloads; no
        // floating-point arithmetic is applied to these arbitrary input bits.
        out.write(base + 8u, bitcast<std::uint32_t>(bitcast<float>(old)));
        const Float product = def(.7f) * .2f;
        const Float fp = product + .1f;
        out.write(base + 9u, bitcast<std::uint32_t>(fp));
        const Float3 vector = float3{.7f, .2f, -0.f};
        out.write(base + 10u, bitcast<std::uint32_t>(extract<2>(vector)));
        out.write(base + 11u, cast<std::uint32_t>(id % 2u == 0u));
        // Each invocation owns one shared slot; no inter-invocation visibility
        // or barrier is needed to witness a lowered shared-memory snapshot.
        ThreadgroupArray<std::uint32_t, 16> shared;
        const auto slot = thread_id().x;
        shared.write(slot, 41u);
        const auto shared_saved = shared.read(slot);
        shared.write(slot, 59u);
        out.write(base + 12u, shared_saved);
        out.write(base + 13u, shared.read(slot));
    }};
}

auto barrier_kernel() {
    return Kernel1D{[](BufferReadWrite<std::uint32_t> memory, BufferWrite<std::uint32_t> out) {
        const auto id = dispatch_id().x;
        const auto local = thread_id().x;
        const auto saved = memory.read(id);
        ThreadgroupArray<std::uint32_t, 16> shared;
        shared.write(local, saved);
        threadgroup_barrier();
        memory.write(id, saved + 11u);
        out.write(id * 2u, saved);
        out.write(id * 2u + 1u, shared.read(local));
    }};
}

auto negation_kernel() {
    return Kernel1D{[](BufferRead<uint4> bits, BufferWrite<uint4> vectors, BufferWrite<std::uint32_t> scalars) {
        const auto id = dispatch_id().x;
        const auto input = bits.read(id);
        Var<float4> vector = bitcast<float4>(input);
        Var<float> scalar = bitcast<float>(extract<0>(input));
        const auto snapshot = vector.load();
        if_(id % 2u != 0u, [&] { vector = -vector; });
        if_(id % 2u != 0u, [&] { scalar = -scalar; });
        vectors.write(id * 2u, bitcast<uint4>(vector.load()));
        vectors.write(id * 2u + 1u, bitcast<uint4>(snapshot));
        scalars.write(id, bitcast<std::uint32_t>(scalar.load()));
    }};
}

void selection_contracts() {
    const auto kernel = negation_kernel();
    const auto strict = require(codegen::compile_spirv(runes::tests::executable(kernel)));
    const auto guarded_negation =
        require(codegen::compile_spirv(runes::tests::executable(kernel), {.immutable_locals = false}));
    const auto relaxed = require(codegen::compile_spirv(runes::tests::executable(kernel), {.fast_math = true}));
    // Every compute entry keeps one dispatch-bounds guard around its body.
    check(occurrences(strict.assembly, "OpBranchConditional ") == 1 && occurrences(strict.assembly, "OpSelect ") == 2,
          "pure strict scalar/vector negation did not use selection");
    check(occurrences(relaxed.assembly, "OpBranchConditional ") == 3, "fast-math negation was speculated");
    check(occurrences(guarded_negation.assembly, "OpBranchConditional ") == 3 &&
              occurrences(guarded_negation.assembly, "OpSelect ") == 0 &&
              occurrences(strict.assembly, "OpFNegate ") == 2 &&
              occurrences(guarded_negation.assembly, "OpFNegate ") == 2,
          "selection changed native negation or lost the guarded reference");

    // Loads, effects, floating arithmetic and matrix negation must retain their
    // guards. In particular an inactive resource access cannot be made eager.
    const Kernel1D guarded = [](BufferReadWrite<float> input, BufferWrite<float> output) {
        const auto id = dispatch_id().x;
        const auto x = input.read(0u);
        Var<float> loaded = x, sum = x, product = x;
        Var<float3x3> matrix = float3x3{};
        if_(id != 0u, [&] { loaded = -input.read(id); });
        if_(id != 0u, [&] { sum = x + 1.f; });
        if_(id != 0u, [&] { product = x * 2.f; });
        if_(id != 0u, [&] { matrix = -matrix; });
        if_(id != 0u, [&] { input.write(id, -x); });
        output.write(0u, loaded);
        output.write(1u, sum);
        output.write(2u, product);
        output.write(3u, extract<0>(extract<0>(matrix.load())));
    };
    const auto artifact = require(codegen::compile_spirv(runes::tests::executable(guarded)));
    check(occurrences(artifact.assembly, "OpBranchConditional ") == 6,
          "selection moved guarded resources, effects or floating arithmetic");
}

void lowering_contracts() {
    const auto kernel = ordered_kernel();
    const auto &f = runes::tests::executable(kernel);
    const auto hash = ir::stable_hash(f);
    const auto off = require(codegen::compile_spirv(f, {.fast_math = false, .immutable_locals = false}));
    const auto on = require(codegen::compile_spirv(f, {.fast_math = false, .immutable_locals = true}));
    check(hash == ir::stable_hash(f), "lowering mutated the ordinary IR");
    check(off.local_storage.supported && !off.local_storage.enabled && off.local_storage.lowered == 0,
          "disabled lowering diagnostics are incorrect");
    check(on.local_storage.enabled && !on.local_storage.control_flow_fallback &&
              on.local_storage.lowered == on.local_storage.eligible && on.local_storage.lowered > 0 &&
              on.local_storage.mutable_locals > 0 && on.local_storage.retained == on.local_storage.mutable_locals,
          "write-once/mutable local classification is incorrect");
    check(function_variables(off.assembly) == off.local_storage.function_variables &&
              function_variables(on.assembly) == on.local_storage.function_variables &&
              off.local_storage.function_variables - on.local_storage.function_variables == on.local_storage.lowered,
          "Function storage reduction differs from the reported local bindings");
    check(occurrences(off.assembly, "OpAtomicIAdd") == 1 && occurrences(on.assembly, "OpAtomicIAdd") == 1,
          "atomic effect was duplicated or removed");
    check(occurrences(off.assembly, "OpTypeArray") == occurrences(on.assembly, "OpTypeArray") &&
              f.private_allocations.size() == 1 && f.shared_allocations.size() == 1,
          "private/shared allocation declarations changed");
    for (const auto op : {"OpFAdd", "OpFMul", "NoContraction"})
        check(occurrences(off.assembly, op) == occurrences(on.assembly, op), "strict FP operations changed");
    std::cout << "SPIR-V locals eligible=" << on.local_storage.eligible << " lowered=" << on.local_storage.lowered
              << " retained=" << on.local_storage.retained << " mutable=" << on.local_storage.mutable_locals
              << " Function variables=" << off.local_storage.function_variables << "->"
              << on.local_storage.function_variables << '\n';

    const auto barrier = barrier_kernel();
    const auto barrier_off =
        require(codegen::compile_spirv(runes::tests::executable(barrier), {.immutable_locals = false}));
    const auto barrier_on =
        require(codegen::compile_spirv(runes::tests::executable(barrier), {.immutable_locals = true}));
    check(barrier_on.local_storage.control_flow_fallback && barrier_on.local_storage.eligible > 0 &&
              barrier_on.local_storage.lowered == 0 && barrier_on.words == barrier_off.words,
          "barrier-separated active regions did not retain the original storage lowering");

    Kernel1D ray = [](AccelRef accel, BufferWrite<float> out) {
        const Ray r{float3{0.f, 0.f, 1.f}, float3{0.f, 0.f, -1.f}, 0.f, 100.f};
        const auto hit = trace_closest(accel, r);
        const auto snapshot = hit.t + .25f;
        out.write(0u, snapshot);
        out.write(1u, cast<float>(occluded(accel, r)));
    };
    const auto ray_off = require(codegen::compile_spirv(runes::tests::executable(ray), {.immutable_locals = false}));
    const auto ray_on = require(codegen::compile_spirv(runes::tests::executable(ray), {.immutable_locals = true}));
    check(ray_on.local_storage.retained == 0 && ray_on.local_storage.lowered > 0 &&
              function_variables(ray_off.assembly) == ray_off.local_storage.function_variables &&
              function_variables(ray_on.assembly) == ray_on.local_storage.function_variables &&
              occurrences(ray_off.assembly, "OpRayQueryInitializeKHR") == 2 &&
              occurrences(ray_on.assembly, "OpRayQueryInitializeKHR") == 2 &&
              ray_off.local_storage.function_variables - ray_on.local_storage.function_variables ==
                  ray_on.local_storage.lowered,
          "trace storage/effects changed");

    // Disabled lowering cannot hide malformed scope/declaration input either.
    auto invalid = runes::tests::executable(barrier);
    invalid.block(invalid.entry_block)
        .statements.insert(invalid.block(invalid.entry_block).statements.begin(),
                           invalid.block(invalid.entry_block).statements.front());
    check(!codegen::compile_spirv(invalid, {.immutable_locals = false}) &&
              !codegen::compile_spirv(invalid, {.immutable_locals = true}),
          "lowering hid an invalid duplicate local declaration");
}

#ifdef RUNES_TEST_VULKAN
void native_negation(const Device &device) {
    constexpr std::array<std::uint32_t, 16> words{
        0u,          0x80000000u, 1u,          0x80000001u, 0x007fffffu, 0x807fffffu, 0x00800000u, 0x80800000u,
        0x3f800000u, 0xbf800000u, 0x7f800000u, 0xff800000u, 0x7fc12345u, 0xffc12345u, 0x7f800001u, 0xff800001u};
    std::array<uint4, 32> values{};
    for (unsigned i = 0; i < values.size(); ++i)
        for (unsigned c = 0; c < 4; ++c) values[i][c] = words[(i / 2 + c) % words.size()];
    auto input = require(device.create_buffer<uint4>(values));
    auto vectors = device.create_buffer<uint4>(values.size() * 2);
    auto scalars = device.create_buffer<std::uint32_t>(values.size());
    const auto kernel = negation_kernel();
    std::vector<uint4> reference;
    std::vector<std::uint32_t> scalar_reference;
    for (bool optimize : {false, true})
        for (bool locals : {false, true}) {
            const auto pipeline =
                require(device.compile(kernel, {.optimize_ir = optimize, .spirv_immutable_locals = locals}));
            CommandEncoder commands;
            require(commands.dispatch(pipeline(input, vectors, scalars), values.size(), 16));
            require(require(device.submit(std::move(commands))).wait());
            const auto actual = require(vectors.download());
            const auto scalar = require(scalars.download());
            // Compare against the same device with ordinary branch/local storage.
            // Native FP negation may flush subnormals; selection must preserve
            // that existing behavior, as well as every inactive value/snapshot.
            if (!optimize && !locals) {
                reference = actual;
                scalar_reference = scalar;
            }
            check(actual == reference && scalar == scalar_reference,
                  "conditional negation changed bits relative to the guarded device reference");
            for (unsigned i = 0; i < values.size(); ++i) {
                const auto sign = i % 2 ? 0x80000000u : 0u;
                for (unsigned c = 0; c < 4; ++c) {
                    check(actual[i * 2 + 1][c] == values[i][c], "conditional negation changed a saved snapshot");
                    const auto magnitude = values[i][c] & 0x7fffffffu;
                    if (!sign || magnitude == 0 || (magnitude >= 0x00800000u && magnitude <= 0x7f800000u))
                        check(actual[i * 2][c] == (values[i][c] ^ sign),
                              "conditional negation changed an inactive value, zero, normal or infinity");
                }
                check(scalar[i] == actual[i * 2][0], "scalar and vector native negation differ");
            }
        }
}

void native_parity() {
    auto device = require(vulkan::create_device({.validation = std::getenv("RUNES_VULKAN_VALIDATION") != nullptr}));
    native_negation(device);
    const std::array<std::uint32_t, 16> initial{
        0u,          0x80000000u, 0x00000001u, 0x007fffffu, 0x00800000u, 0x3f333333u, 0x7f800000u, 0xff800000u,
        0x7fc12345u, 0xffc12345u, 17u,         101u,        65535u,      0xfffffffeu, 0xffffffffu, 0x7fffffffu};
    volatile float product = .7f * .2f;
    const auto fp_bits = std::bit_cast<std::uint32_t>(product + .1f);
    const auto ordered = ordered_kernel();
    const auto barrier = barrier_kernel();
    for (unsigned fixture = 0; fixture < 2; ++fixture) {
        const auto source = fixture ? runes::tests::executable_ptr(barrier) : runes::tests::executable_ptr(ordered);
        const unsigned width = fixture ? 2u : 14u;
        std::array<std::vector<std::uint32_t>, 2> outputs, memories;
        std::array<std::shared_ptr<rhi::PipelineImpl>, 2> pipelines;
        std::array<CompilationDiagnostics, 2> diagnostics;
        for (unsigned variant = 0; variant < 2; ++variant) {
            pipelines[variant] =
                require(device.implementation()->compile(source, {.fast_math = false,
                                                                  .initial_threadgroup = {16, 1, 1},
                                                                  .optimize_ir = false,
                                                                  .spirv_immutable_locals = variant != 0,
                                                                  .diagnostics = &diagnostics[variant]}));
            check(diagnostics[variant].backend_cache_lookup && !diagnostics[variant].backend_cache_hit,
                  "off/on compilation unexpectedly shared a cached pipeline");
            auto memory = device.create_buffer<std::uint32_t>(16);
            auto output = device.create_buffer<std::uint32_t>(16 * width);
            require(memory.upload(std::span<const std::uint32_t>{initial}));
            rhi::CommandList commands;
            commands.commands.push_back(
                rhi::DispatchCommand{pipelines[variant], {memory.binding(), output.binding()}, {16, 1, 1}, {16, 1, 1}});
            auto stream = require(device.implementation()->default_stream());
            require(require(rhi::submit_commands(device.implementation(), stream, std::move(commands)))->wait());
            outputs[variant] = require(output.download());
            memories[variant] = require(memory.download());
            for (unsigned i = 0; i < 16; ++i) {
                const auto base = i * width;
                check(outputs[variant][base] == initial[i], "resource snapshot moved after a store");
                if (fixture) {
                    check(outputs[variant][base + 1] == initial[i] && memories[variant][i] == initial[i] + 11u,
                          "cross-barrier/shared snapshot semantics changed");
                } else {
                    const std::array expected{initial[i],
                                              initial[i] + 1u,
                                              initial[i] + 4u,
                                              13u,
                                              i % 2u == 0 ? 7u : 9u,
                                              18u,
                                              3u,
                                              8u,
                                              initial[i],
                                              fp_bits,
                                              0x80000000u,
                                              static_cast<std::uint32_t>(i % 2u == 0),
                                              41u,
                                              59u};
                    for (unsigned field = 0; field < width; ++field)
                        check(outputs[variant][base + field] == expected[field],
                              "loop/branch/ref/FP/effect output differs from the independent contract");
                    check(memories[variant][i] == initial[i] + 4u, "atomic effect count changed");
                }
            }
            CompilationDiagnostics hit;
            const auto cached =
                require(device.implementation()->compile(source, {.fast_math = false,
                                                                  .initial_threadgroup = {16, 1, 1},
                                                                  .optimize_ir = false,
                                                                  .spirv_immutable_locals = variant != 0,
                                                                  .diagnostics = &hit}));
            check(hit.backend_cache_lookup && hit.backend_cache_hit &&
                      hit.local_storage.lowered == diagnostics[variant].local_storage.lowered &&
                      hit.local_storage.function_variables == diagnostics[variant].local_storage.function_variables &&
                      cached == pipelines[variant],
                  "cache hit lost its actual local storage diagnostics");
        }
        check(outputs[0] == outputs[1] && memories[0] == memories[1], "off/on Vulkan raw words differ");
        check(diagnostics[1].local_storage.enabled && (fixture ? diagnostics[1].local_storage.control_flow_fallback &&
                                                                     diagnostics[1].local_storage.lowered == 0
                                                               : diagnostics[1].local_storage.lowered > 0),
              "native lowering mode was not reported");
    }
}
#endif
} // namespace

int main(int argc, char **argv) {
    try {
        selection_contracts();
        lowering_contracts();
        if (argc == 2 && std::string_view{argv[1]} == "--vulkan") {
#ifdef RUNES_TEST_VULKAN
            native_parity();
#else
            return 77;
#endif
        } else
            check(argc == 1, "expected no argument or --vulkan");
        std::cout << "SPIR-V immutable-local contracts passed\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
