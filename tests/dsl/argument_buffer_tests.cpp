#include "../common/recording.hpp"
#include "../common/backend_device.hpp"
#ifdef RUNES_TEST_MSL
#include <runes/codegen/msl.hpp>
#endif
#ifdef RUNES_TEST_SPIRV
#include <runes/codegen/spirv.hpp>
#endif

#include <algorithm>
#include <array>
#include <future>
#include <iostream>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace runes;

namespace {
using U32 = std::uint32_t;
void check(bool condition, const char *message) {
    if (!condition) { throw std::runtime_error{message}; }
}
template<typename T> T require(std::expected<T, Error> value) {
    if (!value) { throw std::runtime_error{value.error().describe()}; }
    return std::move(*value);
}
void require(std::expected<void, Error> value) {
    if (!value) { throw std::runtime_error{value.error().describe()}; }
}

ir::Function resources(runes::ParameterKind kind, U32 count) {
    Kernel1D empty = [] {};
    auto function = runes::tests::executable(empty);
    for (U32 i = 0; i < count; ++i) {
        function.parameters.push_back({.name = "arg" + std::to_string(i),
                                       .kind = kind,
                                       .element_type = kind == runes::ParameterKind::sampler ? runes::Type{}
                                                       : kind == runes::ParameterKind::texture
                                                           ? runes::type_of<float4>()
                                                           : runes::type_of<U32>()});
    }
    return function;
}

#ifdef RUNES_TEST_MSL
void codegen_boundaries() {
    const std::array cases{std::pair{runes::ParameterKind::buffer, 29u}, std::pair{runes::ParameterKind::uniform, 29u},
                           std::pair{runes::ParameterKind::texture, 31u},
                           std::pair{runes::ParameterKind::sampler, 16u}};
    for (const auto &[kind, limit] : cases) {
        const auto direct = require(codegen::compile_msl(resources(kind, limit)));
        check(!direct.bindings.uses_argument_buffer && direct.source.find("[[id(") == std::string::npos,
              "small compute kernels changed their direct binding ABI");
        const auto forced = require(codegen::compile_msl(resources(kind, 2u),
                                                       {.force_argument_buffer = true}));
        check(forced.bindings.uses_argument_buffer && forced.bindings.metadata_buffer_slot == 1u &&
              forced.source.find("arg1 [[id(1)]]") != std::string::npos,
              "alias specialization did not use the requested argument-buffer ABI");
        for (const auto count : {limit + 1u, 64u}) {
            const auto packed = require(codegen::compile_msl(resources(kind, count)));
            check(packed.bindings.uses_argument_buffer &&
                  packed.source.find("arg" + std::to_string(count - 1u) + " [[id(" +
                                     std::to_string(count - 1u) + ")]]") != std::string::npos,
                  "overflow resources did not receive argument-buffer IDs");
            check(packed.bindings.metadata_buffer_slot == 1u,
                  "overflow metadata does not use its reserved direct buffer slot");
            for (U32 i = 0; i < count; ++i) {
                check(packed.bindings.parameters[i].slot == i,
                      "argument-buffer layout did not preserve parameter order");
            }
        }
    }
    auto graphics = resources(runes::ParameterKind::buffer, 31u);
    graphics.entry = runes::EntryKind::fragment;
    graphics.dimensions = 0;
    check(!codegen::msl_binding_layout(graphics), "graphics overflow unexpectedly changed its ABI");
    check(!codegen::msl_binding_layout(graphics, true),
          "compute alias specialization changed the graphics binding ABI");

    auto mixed = resources(ParameterKind::texture, 4u);
    mixed.parameters[0].texture_count = 4u;
    mixed.parameters[2].texture_count = 7u;
    const auto table_layout = require(codegen::msl_binding_layout(mixed));
    check(table_layout.uses_argument_buffer && table_layout.parameters[0].slot == 0 &&
              table_layout.parameters[1].slot == 4 && table_layout.parameters[2].slot == 5 &&
              table_layout.parameters[3].slot == 12, "texture array argument IDs overlap");
    mixed.parameters[0].texture_count = 0xffffffffu;
    check(!codegen::msl_binding_layout(mixed), "argument descriptor ID overflow was accepted");
}
#endif

#if defined(RUNES_TEST_MSL) || defined(RUNES_TEST_SPIRV)
void texture_access_codegen() {
    Kernel1D kernel = [](TextureRead<float4> sampled, TextureRead<float4> read, TextureWrite<float4> write,
                         TextureReadWrite<float4> read_write, TextureRead<float4>, TextureRead<float4> size_only,
                         SamplerRef sampler) {
        write.write(uint2{0, 0}, sampled.sample_level(sampler, float2{.5f, .5f}, 0.f) + read.read(uint2{0, 0}));
        if_(size_only.size().x != 0u, [&] { read_write.write(uint2{0, 0}, read_write.read(uint2{0, 0})); });
    };
#ifdef RUNES_TEST_MSL
    const std::array modes{"sample", "read", "write", "read_write", "read", "read"};
    for (const bool indirect : {false, true}) {
        const auto artifact =
            require(codegen::compile_msl(runes::tests::executable(kernel), {.force_argument_buffer = indirect}));
        for (std::size_t i = 0; i < modes.size(); ++i)
            check(artifact.source.contains("texture2d<float, access::" + std::string{modes[i]} + "> arg" + std::to_string(i)),
                  "MSL texture access mode changed in direct or argument-buffer declarations");
    }
#endif

    auto writable_sample = runes::tests::executable(kernel);
    writable_sample.parameters[0].access = runes::ResourceAccess::read_write;
#ifdef RUNES_TEST_MSL
    const auto result = codegen::compile_msl(writable_sample);
    check(!result && result.error().code == ErrorCode::unsupported &&
              result.error().message == "a v0.1 texture parameter cannot mix sampling with read/write access",
          "MSL accepted sampling from a writable texture");
#endif

    auto mixed_sample = runes::tests::executable(kernel);
    // Even an unused read contributes to the parameter's MSL access contract.
    auto unused_read = *std::find_if(mixed_sample.nodes.begin(), mixed_sample.nodes.end(), [](const auto &node) {
        return node.kind == ir::NodeKind::texture_read;
    });
    unused_read.id = static_cast<ir::NodeId>(mixed_sample.nodes.size());
    unused_read.index = 0;
    mixed_sample.nodes.push_back(std::move(unused_read));
#ifdef RUNES_TEST_MSL
    const auto mixed_result = codegen::compile_msl(mixed_sample);
    check(!mixed_result && mixed_result.error().code == ErrorCode::unsupported &&
              mixed_result.error().message == "a v0.1 texture parameter cannot mix sampling with read/write access",
          "MSL accepted mixed sampling and direct reads from one texture");
#endif

#ifdef RUNES_TEST_SPIRV
    const auto spirv = require(codegen::compile_spirv(runes::tests::executable(kernel)));
    const std::array kinds{codegen::SpirvResourceKind::sampled_image, codegen::SpirvResourceKind::storage_image,
                           codegen::SpirvResourceKind::storage_image, codegen::SpirvResourceKind::storage_image,
                           codegen::SpirvResourceKind::storage_image, codegen::SpirvResourceKind::storage_image,
                           codegen::SpirvResourceKind::sampler};
    check(spirv.parameters.size() == kinds.size(), "SPIR-V texture reflection lost a parameter");
    for (std::size_t i = 0; i < kinds.size(); ++i)
        check(spirv.parameters[i].binding == i && spirv.parameters[i].kind == kinds[i] &&
                  spirv.parameters[i].access == runes::tests::executable(kernel).parameters[i].access,
              "SPIR-V texture reflection changed resource kind, access or binding order");
    for (const auto *invalid : {&writable_sample, &mixed_sample}) {
        const auto rejected = codegen::compile_spirv(*invalid);
        check(!rejected && rejected.error().code == ErrorCode::compilation_failed &&
                  rejected.error().message == "a sampled texture cannot also use direct read/write access",
              "SPIR-V accepted mixed sampling and direct read/write access");
    }
#endif
}
#endif

#ifdef RUNES_TEST_SPIRV
bool resource_decoration(const std::string &assembly, U32 binding, const char *decoration) {
    std::istringstream lines{assembly};
    for (std::string line; std::getline(lines, line);) {
        if (!line.ends_with(" Binding " + std::to_string(binding))) continue;
        const auto start = line.find('%');
        const auto id = line.substr(start, line.find(' ', start) - start);
        return assembly.find("OpDecorate " + id + ' ' + decoration + '\n') != std::string::npos;
    }
    throw std::runtime_error{"SPIR-V resource binding was not emitted"};
}

void alias_decorations() {
    for (const auto kind : {runes::ParameterKind::buffer, runes::ParameterKind::texture}) {
        auto function = resources(kind, 2u);
        const auto readonly = require(codegen::compile_spirv(function));
        for (U32 i = 0; i < 2; ++i) {
            check(resource_decoration(readonly.assembly, i, "Aliased") &&
                  resource_decoration(readonly.assembly, i, "NonWritable"),
                  "read-only resources lost their alias or read-only contract");
        }
        function.parameters[1].access = runes::ResourceAccess::read_write;
        function.parameters.push_back(
            {.name = "uniform", .kind = runes::ParameterKind::uniform, .element_type = runes::type_of<U32>()});
        const auto writable = require(codegen::compile_spirv(function));
        for (U32 i = 0; i < 2; ++i) {
            check(resource_decoration(writable.assembly, i, "Aliased") &&
                  !resource_decoration(writable.assembly, i, "NonWritable"),
                  "potentially modified alias was declared immutable");
        }
        check(resource_decoration(writable.assembly, 2u, "NonWritable") &&
              !resource_decoration(writable.assembly, 2u, "Aliased") &&
              resource_decoration(writable.assembly, writable.metadata_binding, "NonWritable"),
              "uniform/metadata allocations lost their read-only contract");
    }
}
#endif

void dispatch_values(Device &device) {
    // Place vectors and a padded matrix immediately after a single word.
    Kernel1D kernel = [](UInt index, BufferWrite<float4> output, Bool3 mask, Float3 v, Value<float3x3> m,
                         Uniform<float> extra) {
        output.write(index, dsl::make_float4(cast<float>(mask.y), v.z, dsl::extract<2>(m).z,
                                             extra.value() + cast<float>(dispatch_size().x)));
    };
    check(!kernel.build_error(), "dispatch values were rejected during recording");
#if defined(RUNES_TEST_MSL) || defined(RUNES_TEST_SPIRV)
    const auto function = tests::executable(kernel);
    constexpr U32 words = 1 + 4 + 4 + 12;
#endif
#ifdef RUNES_TEST_MSL
    for (const bool indirect : {false, true}) {
        const auto artifact = require(codegen::compile_msl(function, {.force_argument_buffer = indirect}));
        const auto &layout = artifact.bindings;
        check(layout.uses_argument_buffer == indirect && layout.value_words == words &&
                  layout.parameters[1].slot == 0 && layout.parameters[5].slot == 1 &&
                  layout.parameters[4].slot == 9 && layout.metadata_buffer_slot == (indirect ? 1u : 2u),
              "MSL values consumed resource slots or lost padded word offsets");
        check(artifact.source.contains("runes_params.value2[1]") &&
                  artifact.source.contains("runes_params.value4[10]") && !artifact.source.contains("arg0 [["),
              "MSL metadata lost the boolean or matrix layout");
    }
#endif
#ifdef RUNES_TEST_SPIRV
    for (const U32 limit : {words * 4u, words * 4u - 4u, 0u}) {
        const auto artifact = require(codegen::compile_spirv(function, {.max_push_constant_bytes = limit}));
        const bool pushed = limit == words * 4u;
        check(artifact.uses_push_constants == pushed && artifact.assembly.contains("PushConstant") == pushed &&
                  artifact.value_words == words && artifact.parameters[4].kind == codegen::SpirvResourceKind::value &&
                  artifact.parameters[4].binding == 9 && !artifact.assembly.contains(" Binding 0\n"),
              "SPIR-V value packing or push constant limit mismatch");
    }
#endif
    const float3x3 matrix{{float3{1, 2, 3}, float3{4, 5, 6}, float3{7, 8, 9}}};
    auto output = device.create_buffer<float4>(2);
    auto extra = device.create_uniform(10.f);
    auto pipeline = require(device.compile(kernel));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(0u, output, bool3{false, true, false}, float3{2, 3, 5}, matrix, extra), 1u));
    require(commands.dispatch(pipeline(1u, output, bool3{true, false, true}, float3{5, 7, 11}, matrix, extra), 1u));
    require(require(device.submit(std::move(commands))).wait());
    check(require(output.download()) == std::vector<float4>{{1, 5, 9, 11}, {0, 11, 9, 11}},
          "dispatch values mixed snapshots or misread word padding");

    // Exercise both the Vulkan spill path and Metal's large metadata buffer.
    using Table = std::array<uint4, 257>;
    Kernel1D large = [](Value<Table> table, BufferWrite<uint4> out, UInt index) {
        out.write(index, table.get<256>() + table.get<0>());
    };
    Table table{};
    table.front() = {1, 2, 3, 4};
    table.back() = {5, 7, 11, 13};
    auto target = device.create_buffer<uint4>(2);
    auto spilled = require(device.compile(large));
    CommandEncoder spill;
    require(spill.dispatch(spilled(table, target, 0u), 1u));
    table.back() = {17, 19, 23, 29};
    require(spill.dispatch(spilled(table, target, 1u), 1u));
    require(require(device.submit(std::move(spill))).wait());
    check(require(target.download()) == std::vector<uint4>{{6, 9, 14, 17}, {18, 21, 26, 33}},
          "spilled values reused a later dispatch or lost the end of an aggregate");
}

void buffer_alias_snapshots(Device &device) {
    Kernel1D kernel = [](BufferRead<U32> input, BufferReadWrite<U32> memory, BufferWrite<U32> output) {
        const auto i = dispatch_id().x;
        const auto before = input.read(i);
        memory.write(i, before + 3u);
        const auto after_store = input.read(i);
        const auto previous = memory.atomic_fetch_add(i, 5u);
        const auto after_atomic = input.read(i);
        output.write(i * 4u, before);
        output.write(i * 4u + 1u, after_store);
        output.write(i * 4u + 2u, previous);
        output.write(i * 4u + 3u, after_atomic);
    };
    std::vector<U32> initial(19);
    for (U32 i = 0; i < initial.size(); ++i) initial[i] = i + 101u;
    for (const bool optimize : {false, true}) {
        for (const bool immutable : {false, true}) {
            auto pipeline = require(device.compile(kernel, {.optimize_ir = optimize,
                .spirv_immutable_locals = immutable}));
            auto input = require(device.create_buffer<U32>(std::span{initial}));
            auto memory = device.create_buffer<U32>(initial.size());
            auto aliased_output = device.create_buffer<U32>(initial.size() * 4u);
            auto distinct_output = device.create_buffer<U32>(initial.size() * 4u);
            CommandEncoder commands;
            require(commands.dispatch(pipeline(input, input, aliased_output), 19u));
            // Rebind the same pipeline to independent storage within one submission.
            require(commands.dispatch(pipeline(input, memory, distinct_output), 19u));
            require(require(device.submit(std::move(commands))).wait());
            const auto aliased = require(aliased_output.download());
            const auto distinct = require(distinct_output.download());
            const auto updated_input = require(input.download());
            const auto updated_memory = require(memory.download());
            for (U32 i = 0; i < initial.size(); ++i) {
                const std::array expected_alias{initial[i], initial[i] + 3u, initial[i] + 3u, initial[i] + 8u};
                const std::array expected_distinct{initial[i] + 8u, initial[i] + 8u,
                                                   initial[i] + 11u, initial[i] + 8u};
                for (U32 field = 0; field < 4; ++field) {
                    check(aliased[i * 4u + field] == expected_alias[field],
                          "buffer alias snapshot crossed a store or atomic effect");
                    check(distinct[i * 4u + field] == expected_distinct[field],
                          "independent binding retained a previous alias");
                }
                check(updated_input[i] == initial[i] + 8u && updated_memory[i] == initial[i] + 16u,
                      "alias stores or atomics did not execute exactly once");
            }
        }
    }
}

void texture_alias_snapshots(Device &device) {
    Kernel1D kernel = [](TextureRead<float4> input, TextureWrite<float4> memory, BufferWrite<float4> output) {
        const auto before = input.read(uint2{0, 0});
        memory.write(uint2{0, 0}, before + float4{1, 2, 3, 4});
        output.write(0u, before);
        output.write(1u, input.read(uint2{0, 0}));
    };
    const std::array initial{float4{11, 13, 17, 19}};
    for (const bool optimize : {false, true}) {
        auto input = device.create_texture2d<float4>(1u, 1u);
        require(input.upload(std::span{initial}));
        auto output = device.create_buffer<float4>(2u);
        auto pipeline = require(device.compile(kernel, {.optimize_ir = optimize}));
        CommandEncoder commands;
        require(commands.dispatch(pipeline(input, input, output), 1u));
        require(require(device.submit(std::move(commands))).wait());
        check(require(output.download()) == std::vector<float4>{initial[0], float4{12, 15, 20, 23}},
              "texture alias snapshot crossed a store");
    }
    Kernel1D inplace = [](TextureReadWrite<float4> memory, BufferWrite<float4> output) {
        const auto before = memory.read(uint2{0, 0});
        memory.write(uint2{0, 0}, before + float4{1, 2, 3, 4});
        output.write(0u, before);
        output.write(1u, memory.read(uint2{0, 0}));
    };
#ifdef RUNES_TEST_MSL
    check(require(codegen::compile_msl(runes::tests::executable(inplace))).source.find(".fence();") !=
              std::string::npos,
          "read/write texture lowering omitted same-thread synchronization");
#endif
    auto input = device.create_texture2d<float4>(1u, 1u);
    require(input.upload(std::span{initial}));
    auto output = device.create_buffer<float4>(2u);
    auto pipeline = require(device.compile(inplace));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(input, output), 1u));
    require(require(device.submit(std::move(commands))).wait());
    check(require(output.download()) == std::vector<float4>{initial[0], float4{12, 15, 20, 23}},
          "read/write texture did not observe its own store");
}

void concurrent_alias_bindings(Device &device) {
    Kernel1D kernel = [](BufferRead<U32> input, BufferWrite<U32> left,
                         BufferWrite<U32> right, BufferWrite<U32> output) {
        const auto i = dispatch_id().x;
        const auto before = input.read(i);
        left.write(i, before + 3u);
        const auto middle = input.read(i);
        right.write(i, middle + 5u);
        output.write(i * 3u, before);
        output.write(i * 3u + 1u, middle);
        output.write(i * 3u + 2u, input.read(i));
    };
    auto pipeline = require(device.compile(kernel));
    const std::array streams{require(device.create_stream()), require(device.create_stream())};
    std::vector<std::future<void>> jobs;
    for (U32 job = 0; job < 6; ++job) {
        jobs.push_back(std::async(std::launch::async, [&, job] {
            std::vector<U32> initial(19u, 101u + job);
            auto input = require(device.create_buffer<U32>(std::span{initial}));
            auto independent = device.create_buffer<U32>(initial.size());
            auto output = device.create_buffer<U32>(initial.size() * 3u);
            const bool alias_left = job % 2u == 0u;
            CommandEncoder commands;
            require(commands.dispatch(pipeline(input, alias_left ? input : independent,
                alias_left ? independent : input, output), 19u));
            require(require(streams[job % streams.size()].submit(std::move(commands))).wait());
            const auto actual = require(output.download());
            for (U32 i = 0; i < initial.size(); ++i) {
                check(actual[i * 3u] == initial[i] &&
                      actual[i * 3u + 1u] == initial[i] + (alias_left ? 3u : 0u) &&
                      actual[i * 3u + 2u] == initial[i] + (alias_left ? 3u : 5u),
                      "concurrent alias variants mixed their bindings or resource state");
            }
        }));
    }
    for (auto &job : jobs) job.get();
}

void dispatch_raw(Device &device, std::shared_ptr<rhi::PipelineImpl> pipeline,
                  std::vector<rhi::ResourceBinding> bindings) {
    rhi::CommandList commands;
    commands.commands.emplace_back(rhi::DispatchCommand{.pipeline = std::move(pipeline),
                                                        .bindings = std::move(bindings),
                                                        .dispatch = DispatchSize::one(1u)});
    commands.usages.push_back(rhi::command_usages(commands.commands.back()));
    auto stream = require(device.implementation()->default_stream());
    require(require(rhi::submit_commands(device.implementation(), stream, std::move(commands)))->wait());
}

bool unused_arguments(Device &device) {
    // Compile and dispatch an entirely unused argument table. Function reflection
    // must retain enough layout information to encode all declared members.
    auto compiled = device.implementation()->compile(
        std::make_shared<const ir::Function>(resources(runes::ParameterKind::buffer, 34u)), {});
    if (!compiled && device.implementation()->kind() == rhi::BackendKind::metal &&
        compiled.error().code == ErrorCode::unsupported &&
        compiled.error().message == "Metal compute argument buffers require Tier 2 support") {
        std::cerr << compiled.error().describe() << '\n';
        return false;
    }
    const std::array initial{23u, 0u};
    auto input = require(device.create_buffer<U32>(std::span{initial}));
    dispatch_raw(device, require(std::move(compiled)), std::vector<rhi::ResourceBinding>(34u, input.binding()));

    // Keep live first/last members with unused resources of every non-ray kind
    // between them, so compiler elimination cannot silently shift the IDs.
    Kernel1D sparse = [](BufferWrite<U32> output, BufferRead<U32> input) {
        output.write(0u, input.read(0u) + input.size());
    };
    auto function = runes::tests::executable(sparse);
    const auto last = function.parameters.back();
    function.parameters.pop_back();
    auto output = device.create_buffer<U32>(1u);
    auto uniform = device.create_uniform(7u);
    auto texture = device.create_texture2d<float4>(1u, 1u);
    auto sampler = device.create_sampler({});
    std::vector<rhi::ResourceBinding> bindings{output.binding()};
    for (U32 i = 1u; i <= 32u; ++i) {
        const auto kind = i == 30u   ? runes::ParameterKind::uniform
                          : i == 31u ? runes::ParameterKind::texture
                          : i == 32u ? runes::ParameterKind::sampler
                                     : runes::ParameterKind::buffer;
        function.parameters.push_back({.name = "arg" + std::to_string(i),
                                       .kind = kind,
                                       .element_type = kind == runes::ParameterKind::sampler ? runes::Type{}
                                                       : kind == runes::ParameterKind::texture
                                                           ? runes::type_of<float4>()
                                                           : runes::type_of<U32>()});
        bindings.push_back(i == 30u ? uniform.binding() : i == 31u ? texture.binding()
                         : i == 32u ? sampler.binding() : input.binding());
    }
    function.parameters.push_back(last);
    function.parameters.back().name = "arg33";
    bindings.push_back(input.binding());
    for (auto &node : function.nodes) {
        if ((node.kind == ir::NodeKind::buffer_read || node.kind == ir::NodeKind::buffer_size) &&
            node.index == 1u) { node.index = 33u; }
    }
    auto pipeline = require(device.implementation()->compile(
        std::make_shared<const ir::Function>(std::move(function)), {}));
    dispatch_raw(device, std::move(pipeline), std::move(bindings));
    check(require(output.download())[0] == 25u,
          "unused argument-buffer members changed the layout or live resource IDs");
    return true;
}

void buffers_and_uniforms(Device &device) {
    std::vector<Buffer<U32>> buffers;
    U32 expected_sum = 0;
    for (U32 i = 0; i < 32u; ++i) {
        std::vector<U32> initial(i % 4u + 2u, i + 1u);
        buffers.push_back(require(device.create_buffer<U32>(std::span{initial})));
        expected_sum += i + 1u + static_cast<U32>(initial.size());
    }
    Kernel1D kernel = [buffers](BufferRead<U32> input, BufferWrite<U32> output,
                                Uniform<bool> flag, Uniform<float3> vector,
                                Uniform<float3x3> matrix, BufferWrite<float> values) {
        Var<std::uint32_t> sum = input.read(0);
        for (const auto &buffer : buffers) {
            const auto previous = buffer->atomic_fetch_add(0, 1u);
            sum.store(sum.load() + (previous + buffer->size()));
            buffer->write(1, previous + 10u);
        }
        output.write(0, sum.load());
        output.write(1, input.size());
        values.write(0, cast<float>(flag.value()));
        const auto v = vector.value();
        const auto m = matrix.value();
        [&]<std::size_t... Row>(std::index_sequence<Row...>) {
            (values.write(static_cast<U32>(1u + Row), dsl::extract<Row>(v)), ...);
            const auto column = [&]<std::size_t Column>() {
                const auto c = dsl::extract<Column>(m);
                (values.write(static_cast<U32>(4u + Column * 3u + Row), dsl::extract<Row>(c)), ...);
            };
            (column.template operator()<Row>(), ...);
        }(std::make_index_sequence<3>{});
    };
    check(!kernel.build_error() && runes::tests::executable(kernel).parameters.size() == 38u,
          "high-resource buffer/uniform kernel did not capture every resource");
#ifdef RUNES_TEST_MSL
    require(codegen::compile_msl(runes::tests::executable(kernel)));
#endif
    auto pipeline = require(device.compile(kernel));
    const std::array initial_a{7u};
    const std::array initial_b{19u, 0u, 0u};
    auto input_a = require(device.create_buffer<U32>(std::span{initial_a}));
    auto input_b = require(device.create_buffer<U32>(std::span{initial_b}));
    auto output_a = device.create_buffer<U32>(2), output_b = device.create_buffer<U32>(2);
    auto values_a = device.create_buffer<float>(13), values_b = device.create_buffer<float>(13);
    auto flag = device.create_uniform(true);
    auto vector = device.create_uniform(float3{2.f, 3.f, 5.f});
    const float3x3 first{{float3{7, 11, 13}, float3{17, 19, 23}, float3{29, 31, 37}}};
    const float3x3 second{{float3{41, 43, 47}, float3{53, 59, 61}, float3{67, 71, 73}}};
    auto matrix = device.create_uniform(first);
    CommandEncoder commands;
    require(commands.dispatch(pipeline(input_a, output_a, flag, vector, matrix, values_a), 1u));
    require(commands.update(flag, false));
    require(commands.update(vector, float3{79.f, 83.f, 89.f}));
    require(commands.update(matrix, second));
    require(commands.dispatch(pipeline(input_b, output_b, flag, vector, matrix, values_b), 1u));
    require(require(device.submit(std::move(commands))).wait());
    check(require(output_a.download()) == std::vector<U32>{expected_sum + 7u, 1u} &&
          require(output_b.download()) == std::vector<U32>{expected_sum + 32u + 19u, 3u},
          "argument-buffer dispatches lost resource identity, atomic ordering, or buffer lengths");
    check(require(values_a.download()) == std::vector<float>{1, 2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37} &&
          require(values_b.download()) == std::vector<float>{0, 79, 83, 89, 41, 43, 47, 53, 59, 61, 67, 71, 73},
          "argument-buffer uniforms lost bool/vector/matrix alignment or ordered updates");
    CommandEncoder reuse;
    require(reuse.dispatch(pipeline(input_a, output_a, flag, vector, matrix, values_a), 1u));
    require(require(device.submit(std::move(reuse))).wait());
    check(require(output_a.download())[0] == expected_sum + 64u + 7u,
          "argument-buffer pipeline reuse retained stale resource state");
    for (U32 i = 0; i < buffers.size(); ++i) {
        const auto actual = require(buffers[i].download());
        check(actual[0] == i + 4u && actual[1] == i + 13u,
              "argument-buffer read/write/atomic access did not reach the bound buffer");
    }
    CommandEncoder aliased;
    require(aliased.dispatch(pipeline(buffers[0], output_a, flag, vector, matrix, values_a), 1u));
    require(require(device.submit(std::move(aliased))).wait());
    check(require(output_a.download()) == std::vector<U32>{expected_sum + 100u, 2u},
          "explicit read alias and captured read/write binding lost their shared buffer state");
}

void texture_tables(Device &device) {
    if (!device.texture_table_features().enabled || device.texture_table_features().max_count < 4) return;
    auto a = device.create_texture2d(1, 1);
    auto b = device.create_texture2d(1, 1);
    require(a.upload(std::array{float4{1, 0, 0, 1}}));
    require(b.upload(std::array{float4{0, 1, 0, 1}}));
    const auto table = require(device.create_texture_table(std::array{a, b, a}));
    const auto sampler = device.create_sampler();
    // The scalar sampler, table, and ordinary texture must have disjoint IDs.
    Callable<float4(unsigned)> fetch = [table, sampler](UInt index) {
        return table->sample_level_or(index, sampler, float2{.5f, .5f}, 0.f, float4{});
    };
    Kernel1D sample = [fetch, b](BufferWrite<float4> output) {
        const auto i = dispatch_id().x;
        output.write(i, fetch(i) + b->read(uint2{}));
    };
#ifdef RUNES_TEST_MSL
    const auto msl = require(codegen::compile_msl(runes::tests::executable(sample)));
    check(msl.bindings.uses_argument_buffer &&
              msl.source.contains("array<texture2d<float, access::sample>, 3>") &&
              msl.source.contains("].sample(arg"), "missing indexed MSL texture sampling");
#endif
    for (const auto policy : {CallPolicy::Inline, CallPolicy::Preserve}) {
        auto output = device.create_buffer<float4>(4u);
        auto pipeline = require(device.compile(sample, {.call_policy = policy}));
        CommandEncoder commands;
        require(commands.dispatch(pipeline(output), 4u));
        require(require(device.submit(std::move(commands))).wait());
        const auto pixels = require(output.download());
        check(pixels[0] == float4{1, 1, 0, 2} && pixels[1] == float4{0, 2, 0, 2} && pixels[2] == pixels[0] &&
                  pixels[3] == float4{0, 1, 0, 1}, "table indexing, repeated textures or guarded sample changed");
    }
}

void textures_and_samplers(Device &device) {
    std::vector<Texture2D<float4>> textures;
    for (U32 i = 0; i < 32u; ++i) {
        auto texture = device.create_texture2d<float4>(1, 1);
        const std::array pixel{float4{static_cast<float>(i + 1u), 2.f, 3.f, 4.f}};
        require(texture.upload(std::span{pixel}));
        textures.push_back(texture);
    }
    Kernel1D read_write = [textures](TextureWrite<float4> output) {
        Var<runes::float4> sum = float4{};
        for (const auto &texture : textures) { sum.store(sum.load() + (texture->read(uint2{0, 0}))); }
        output.write(uint2{0, 0}, sum.load());
    };
    check(!read_write.build_error() && runes::tests::executable(read_write).parameters.size() == 33u,
          "texture overflow test did not bind 33 distinct textures");
#ifdef RUNES_TEST_MSL
    require(codegen::compile_msl(runes::tests::executable(read_write)));
#endif
    auto target = device.create_texture2d<float4>(1, 1);
    auto pipeline = require(device.compile(read_write));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(target), 1u));
    require(require(device.submit(std::move(commands))).wait());
    check(require(target.download())[0] == float4{528, 64, 96, 128},
          "argument-buffer texture read/write access lost a texture binding");

    std::vector<Sampler> samplers;
    for (U32 i = 0; i < 17u; ++i) { samplers.push_back(device.create_sampler({})); }
    Kernel1D sample = [samplers](TextureRead<float4> input, BufferWrite<float4> output) {
        Var<runes::float4> sum = float4{};
        for (const auto &sampler : samplers) {
            sum.store(sum.load() + (input.sample_level(sampler, float2{.5f, .5f}, 0.f)));
        }
        output.write(0, sum.load());
    };
    check(!sample.build_error() && runes::tests::executable(sample).parameters.size() == 19u,
          "sampler overflow test did not bind 17 distinct samplers");
#ifdef RUNES_TEST_MSL
    require(codegen::compile_msl(runes::tests::executable(sample)));
#endif
    auto sampled = device.create_buffer<float4>(1);
    auto sample_pipeline = require(device.compile(sample));
    CommandEncoder sample_commands;
    require(sample_commands.dispatch(sample_pipeline(textures[0], sampled), 1u));
    require(require(device.submit(std::move(sample_commands))).wait());
    check(require(sampled.download())[0] == float4{17, 34, 51, 68},
          "argument-buffer sampler access lost a sampler binding");
}
} // namespace

int main(int argc, char **argv) {
    try {
#ifdef RUNES_TEST_MSL
        codegen_boundaries();
#endif
#if defined(RUNES_TEST_MSL) || defined(RUNES_TEST_SPIRV)
        texture_access_codegen();
#endif
#ifdef RUNES_TEST_SPIRV
        alias_decorations();
#endif
        auto selected = tests::create_device(argc > 1 ? argv[1] : "");
        if (!selected) {
            std::cerr << selected.error().describe() << '\n';
            return selected.error().code == ErrorCode::backend_unavailable ? 77 : 1;
        }
        dispatch_values(*selected);
        texture_tables(*selected);
        buffer_alias_snapshots(*selected);
        texture_alias_snapshots(*selected);
        concurrent_alias_bindings(*selected);
        if (!unused_arguments(*selected)) { return 77; }
        buffers_and_uniforms(*selected);
        textures_and_samplers(*selected);
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
