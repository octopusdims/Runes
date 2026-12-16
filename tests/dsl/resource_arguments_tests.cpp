#include "../common/recording.hpp"
#include "../common/backend_device.hpp"
#ifdef RUNES_TEST_MSL
#include <runes/codegen/msl.hpp>
#endif
#ifdef RUNES_TEST_SPIRV
#include <runes/codegen/spirv.hpp>
#endif

#include <array>
#include <concepts>
#include <cstdint>
#include <iostream>
#include <limits>
#include <optional>
#include <source_location>
#include <span>
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

using namespace runes;

namespace {
using U32 = std::uint32_t;
using ReadBuffer = BufferRead<U32>;
using WriteBuffer = BufferWrite<U32>;
using BufferProxy = BufferReadWrite<U32>;
using PrivateArray = Array<U32, 3>;
using SharedArray = ThreadgroupArray<U32, 3>;

template <typename R, typename I>
concept CanRead = requires(const R &resource, I &&index) { resource.read(std::forward<I>(index)); };
template <typename R, typename I>
concept CanWrite = requires(const R &resource, I &&index) { resource.write(std::forward<I>(index), U32{1}); };
template <typename R, typename I>
concept CanAtomic =
    requires(const R &resource, I &&index) { resource.atomic_fetch_add(std::forward<I>(index), U32{1}); };
template <typename R, typename I>
concept CanArrowRead = requires(const R &resource, I &&index) { resource->read(std::forward<I>(index)); };
template <typename R, typename I>
concept CanArrowWrite = requires(const R &resource, I &&index) { resource->write(std::forward<I>(index), U32{1}); };
template <typename R, typename I>
concept CanArrowAtomic =
    requires(const R &resource, I &&index) { resource->atomic_fetch_add(std::forward<I>(index), U32{1}); };

template <typename I>
constexpr bool accepts_index =
    CanRead<BufferProxy, I> && CanWrite<BufferProxy, I> && CanAtomic<BufferProxy, I> && CanArrowRead<BufferProxy, I> &&
    CanArrowWrite<BufferProxy, I> && CanArrowAtomic<BufferProxy, I> && CanRead<PrivateArray, I> &&
    CanWrite<PrivateArray, I> && CanRead<SharedArray, I> && CanWrite<SharedArray, I> && CanArrowRead<Buffer<U32>, I> &&
    CanArrowWrite<Buffer<U32>, I> && CanArrowAtomic<Buffer<U32>, I>;
template <typename I>
constexpr bool rejects_index =
    !CanRead<BufferProxy, I> && !CanWrite<BufferProxy, I> && !CanAtomic<BufferProxy, I> &&
    !CanArrowRead<BufferProxy, I> && !CanArrowWrite<BufferProxy, I> && !CanArrowAtomic<BufferProxy, I> &&
    !CanRead<PrivateArray, I> && !CanWrite<PrivateArray, I> && !CanRead<SharedArray, I> && !CanWrite<SharedArray, I> &&
    !CanArrowRead<Buffer<U32>, I> && !CanArrowWrite<Buffer<U32>, I> && !CanArrowAtomic<Buffer<U32>, I>;

static_assert(accepts_index<char> && accepts_index<signed char> && accepts_index<unsigned char>);
static_assert(accepts_index<short> && accepts_index<unsigned short> && accepts_index<int> &&
              accepts_index<unsigned int> && accepts_index<long> && accepts_index<unsigned long> &&
              accepts_index<long long> && accepts_index<unsigned long long>);
static_assert(accepts_index<wchar_t> && accepts_index<char8_t> && accepts_index<char16_t> && accepts_index<char32_t> &&
              accepts_index<std::size_t>);
static_assert(accepts_index<UInt> && accepts_index<const UInt &> && accepts_index<Value<U32>> &&
              accepts_index<const Value<U32> &>);
enum class IndexEnum : U32 { zero };
struct ConvertibleIndex {
    operator U32() const;
};
static_assert(rejects_index<bool> && rejects_index<float> && rejects_index<double> && rejects_index<IndexEnum> &&
              rejects_index<ConvertibleIndex>);
static_assert(accepts_index<Var<U32>> && accepts_index<const Var<U32> &>);
static_assert(rejects_index<Var<float>> && rejects_index<Var<std::int32_t>> && rejects_index<Var<bool>>);
static_assert(rejects_index<Int> && rejects_index<Value<std::int32_t>> && rejects_index<Float> && rejects_index<Bool> &&
              rejects_index<UInt2>);
static_assert(CanRead<ReadBuffer, int> && !CanWrite<ReadBuffer, int> && !CanAtomic<ReadBuffer, int>);
static_assert(!CanRead<WriteBuffer, int> && CanWrite<WriteBuffer, int> && !CanAtomic<WriteBuffer, int>);
static_assert(CanAtomic<BufferReadWrite<float>, int>);
static_assert(CanArrowAtomic<BufferReadWrite<float>, int>);
static_assert(!CanAtomic<BufferReadWrite<float2>, int>);

template <typename R, typename C>
concept CanTextureRead = requires(const R &resource, C &&coordinate) { resource.read(std::forward<C>(coordinate)); };
template <typename R, typename C>
concept CanTextureWrite =
    requires(const R &resource, C &&coordinate) { resource.write(std::forward<C>(coordinate), float4{}); };
template <typename R, typename C>
concept CanTextureSample = requires(const R &resource, const SamplerRef &sampler, C &&uv) {
    resource.sample_level(sampler, std::forward<C>(uv), 0.0f);
};
template <typename C>
constexpr bool accepts_coordinate =
    CanTextureRead<TextureRead<float4>, C> && CanTextureWrite<TextureWrite<float4>, C> &&
    requires(const Texture2D<float4> &texture, C &&coordinate) {
        texture->read(std::forward<C>(coordinate));
        texture->write(std::forward<C>(coordinate), float4{});
    };
template <typename C>
constexpr bool accepts_uv = CanTextureSample<TextureRead<float4>, C> &&
                            requires(const Texture2D<float4> &texture, const SamplerRef &sampler, C &&uv) {
                                texture->sample_level(sampler, std::forward<C>(uv), 0.0f);
                            };
static_assert(accepts_coordinate<uint2> && accepts_coordinate<UInt2> && accepts_coordinate<const Value<uint2> &>);
static_assert(accepts_uv<float2> && accepts_uv<Float2> && accepts_uv<const Value<float2> &>);
static_assert(!accepts_coordinate<int2> && !accepts_coordinate<float2> && !accepts_coordinate<uint3> &&
              !accepts_coordinate<UInt> && !accepts_coordinate<Value<int2>>);
static_assert(!accepts_uv<uint2> && !accepts_uv<float3> && !accepts_uv<float> && !accepts_uv<Value<uint2>>);
static_assert(!CanTextureRead<TextureWrite<float4>, uint2> && !CanTextureWrite<TextureRead<float4>, uint2> &&
              !CanTextureSample<TextureWrite<float4>, float2>);

void check(bool condition, const char *message) {
    if (!condition) {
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
template <typename Kernel, typename... Resources>
void dispatch(Device &device, const Kernel &kernel, Resources &&...resources) {
    if (kernel.build_error()) {
        throw std::runtime_error{kernel.build_error()->describe()};
    }
#ifdef RUNES_TEST_MSL
    require(codegen::compile_msl(runes::tests::executable(kernel)));
#endif
#ifdef RUNES_TEST_SPIRV
    require(codegen::compile_spirv(runes::tests::executable(kernel)));
#endif
    auto pipeline = require(device.compile(kernel));
    CommandEncoder commands;
    require(commands.dispatch(pipeline(std::forward<Resources>(resources)...), 1u));
    require(require(device.submit(std::move(commands))).wait());
}
void check_location(const Error &error, std::uint_least32_t line) {
    check(error.code == ErrorCode::invalid_binding, "invalid host index has the wrong error code");
    check(error.location.line == line && error.location.file.find("resource_arguments_tests.cpp") != std::string::npos,
          "invalid host index lost its public operation source location");
}

template <typename I> void host_index(I index, bool valid) {
    for (unsigned operation = 0; operation < 8; ++operation) {
        std::uint_least32_t line = 0;
        Kernel1D kernel = [&](BufferProxy buffer) {
            PrivateArray local;
            SharedArray shared;
            switch (operation) {
            case 0:
                line = __LINE__ + 1;
                (void)buffer.read(index);
                break;
            case 1:
                line = __LINE__ + 1;
                buffer->write(index, 1u);
                break;
            case 2:
                line = __LINE__ + 1;
                (void)buffer.atomic_fetch_add(index, 1u);
                break;
            case 3:
                line = __LINE__ + 1;
                (void)local.read(index);
                break;
            case 4:
                line = __LINE__ + 1;
                local.write(index, 1u);
                break;
            case 5:
                line = __LINE__ + 1;
                (void)shared.read(index);
                break;
            case 6:
                line = __LINE__ + 1;
                shared.write(index, 1u);
                break;
            case 7:
                line = __LINE__ + 1;
                (void)buffer[index].load();
                break;
            }
        };
        check(kernel.build_error().has_value() != valid, "host integral index acceptance changed");
        if (!valid) {
            check_location(*kernel.build_error(), line);
        } else {
            const auto &ir = runes::tests::executable(kernel);
            bool found = false;
            for (const auto &node : ir.nodes) {
                if (node.kind == ir::NodeKind::constant && node.type == runes::type_of<U32>() &&
                    node.immediate[0] == static_cast<U32>(index)) {
                    found = true;
                }
            }
            check(found, "accepted host index did not preserve its u32 literal value");
        }
    }
}
template <typename I> void host_type_bounds() {
    host_index(I{0}, true);
    host_index(std::numeric_limits<I>::lowest(), !std::is_signed_v<I>);
    constexpr auto maximum = std::numeric_limits<I>::max();
    host_index(maximum, static_cast<std::uintmax_t>(maximum) <= std::numeric_limits<U32>::max());
}
void host_bounds() {
    host_type_bounds<char>();
    host_type_bounds<signed char>();
    host_type_bounds<unsigned char>();
    host_type_bounds<short>();
    host_type_bounds<unsigned short>();
    host_type_bounds<int>();
    host_type_bounds<unsigned int>();
    host_type_bounds<long>();
    host_type_bounds<unsigned long>();
    host_type_bounds<long long>();
    host_type_bounds<unsigned long long>();
    host_type_bounds<wchar_t>();
    host_type_bounds<char8_t>();
    host_type_bounds<char16_t>();
    host_type_bounds<char32_t>();
    host_index(std::int64_t{std::numeric_limits<U32>::max()}, true);
    host_index(std::uint64_t{std::numeric_limits<U32>::max()}, true);
    host_index(std::int64_t{std::numeric_limits<U32>::max()} + 1, false);
    host_index(std::uint64_t{std::numeric_limits<U32>::max()} + 1, false);
    host_index(-1, false);
}

void buffers_and_arrays(Device &device) {
    Kernel1D buffers = [](BufferProxy memory, WriteBuffer output) {
        memory.write(0, 10u);
        memory->write(std::uint64_t{1}, 20u);
        UInt index = 0u;
        Value<U32> view = index;
        const auto first = memory.read(index);
        const auto second = memory->read(view);
        memory.write(index, 30u);
        memory->write(view, 40u);
        const auto a = memory.atomic_fetch_add(0ll, 1u);
        const auto b = memory->atomic_fetch_add(index, 2u);
        const auto c = memory.atomic_fetch_add(view, 3u);
        output.write(0, first);
        output->write(1, second);
        output.write(2, a);
        output.write(3, b);
        output.write(4, c);
        output.write(5, memory->read(0));
        output.write(6, memory.read(std::size_t{1}));
    };
    auto memory = device.create_buffer<U32>(2);
    auto output = device.create_buffer<U32>(7);
    dispatch(device, buffers, memory, output);
    check(require(output.download()) == std::vector<U32>{10, 10, 40, 41, 43, 46, 20},
          "buffer dot/arrow host/Var/Value arguments changed reads or atomic effects");

    Kernel1D arrays = [](WriteBuffer output) {
        set_block_size(1);
        PrivateArray local;
        SharedArray shared;
        UInt one = 1u, two = 2u;
        Value<U32> view = two;
        local.write(0, 11u);
        local.write(one, 12u);
        local.write(view, 13u);
        shared.write(0ll, 21u);
        shared.write(one, 22u);
        shared.write(view, 23u);
        threadgroup_barrier();
        output.write(0, local.read(std::size_t{0}));
        output.write(1, local.read(one));
        output.write(2, local.read(view));
        output.write(3, shared.read(0));
        output.write(4, shared.read(one));
        output.write(5, shared.read(view));
    };
    auto array_output = device.create_buffer<U32>(6);
    dispatch(device, arrays, array_output);
    check(require(array_output.download()) == std::vector<U32>{11, 12, 13, 21, 22, 23},
          "private/shared array host/Var/Value index semantics changed");
}

void literal_and_effect_ir(const ir::Function &function) {
    std::size_t locals = 0, reads = 0, atomics = 0;
    for (const auto &block : function.blocks) {
        for (const auto &statement : block.statements) {
            locals += statement.kind == ir::StatementKind::declare_local;
        }
    }
    for (const auto &node : function.nodes) {
        reads += node.kind == ir::NodeKind::buffer_read;
        atomics += node.kind == ir::NodeKind::atomic_fetch_add;
        if (node.kind == ir::NodeKind::buffer_read || node.kind == ir::NodeKind::atomic_fetch_add) {
            check(function.node(node.operands[0]).kind == ir::NodeKind::constant,
                  "host index introduced an intermediate local");
        }
    }
    check(locals == 4 && reads == 1 && atomics == 1,
          "resource argument conversion introduced locals or duplicated read/atomic evaluation");
}
void captured_buffers(Device &device) {
    auto memory = device.create_buffer<U32>(4);
    const std::array<U32, 4> initial{5, 0, 11, 0};
    require(memory.upload(std::span{initial}));
    Kernel1D kernel = [memory] {
        const auto value = memory->read(0);
        memory->write(0, 9u);
        memory->write(1, value + value);
        const auto prior = memory->atomic_fetch_add(2ll, 3u);
        memory->write(3, prior + prior);
    };
    check(!kernel.build_error(), "captured buffer host indices did not record");
    literal_and_effect_ir(runes::tests::executable(kernel));
    dispatch(device, kernel);
    check(require(memory.download()) == std::vector<U32>{9, 10, 14, 22},
          "captured read snapshot or atomic result was evaluated more than once");

    Kernel1D explicit_kernel = [](BufferProxy memory) {
        const auto value = memory.read(0);
        memory.write(0, 9u);
        memory->write(1, value + value);
        const auto prior = memory.atomic_fetch_add(2ll, 3u);
        memory.write(3, prior + prior);
    };
    check(!explicit_kernel.build_error(), "explicit literal index kernel did not record");
    literal_and_effect_ir(runes::tests::executable(explicit_kernel));
    require(memory.upload(std::span{initial}));
    dispatch(device, explicit_kernel, memory);
    check(require(memory.download()) == std::vector<U32>{9, 10, 14, 22},
          "explicit read snapshot or atomic result was evaluated more than once");

    Kernel1D captured_values = [memory] {
        UInt index = 0u;
        Value<U32> view = index;
        memory->write(index, 17u);
        const auto saved = memory->read(view);
        const auto prior = memory->atomic_fetch_add(view, 2u);
        memory->write(1, saved + prior);
    };
    dispatch(device, captured_values);
    check(require(memory.download()) == std::vector<U32>{19, 34, 14, 22},
          "captured Var/Value index forwarding changed reads or atomic effects");

    for (unsigned operation = 0; operation < 4; ++operation) {
        std::uint_least32_t line = 0;
        Kernel1D invalid = [&, memory] {
            switch (operation) {
            case 0:
                line = __LINE__ + 1;
                (void)memory->read(-1);
                break;
            case 1:
                line = __LINE__ + 1;
                memory->write(std::uint64_t{1} << 32, 1u);
                break;
            case 2:
                line = __LINE__ + 1;
                (void)memory->atomic_fetch_add(-1ll, 1u);
                break;
            case 3:
                line = __LINE__ + 1;
                (void)memory->operator[](-1);
                break;
            }
        };
        check(invalid.build_error().has_value(), "captured host index bypassed range checking");
        check_location(*invalid.build_error(), line);
    }
}

void check_pixels(const std::vector<float4> &actual, const std::array<float4, 4> &expected) {
    check(actual.size() >= 3, "texture argument result is too small");
    for (std::size_t i = 0; i < 3; ++i) {
        for (std::size_t channel = 0; channel < 4; ++channel) {
            check(actual[i][channel] == expected[i][channel], "texture coordinate/UV argument changed a pixel");
        }
    }
}
void literal_texture_ir(const ir::Function &function, ir::NodeKind operation) {
    std::size_t locals = 0, operations = 0, literals = 0;
    for (const auto &block : function.blocks) {
        for (const auto &statement : block.statements) {
            locals += statement.kind == ir::StatementKind::declare_local;
        }
    }
    for (const auto &node : function.nodes) {
        if (node.kind == operation) {
            ++operations;
            literals += function.node(node.operands[0]).kind == ir::NodeKind::constant;
        }
    }
    // Immutable literal coordinates/UVs and their copies add no storage.
    // Each of the three resource reads must still have exactly one snapshot.
    check(locals == 3 && operations == 3 && literals == 3,
          "texture coordinate/UV conversion introduced locals or duplicated reads");
}
void textures(Device &device) {
    auto source = device.create_texture2d<float4>(2, 2);
    auto target = device.create_texture2d<float4>(2, 2);
    auto samples = device.create_buffer<float4>(3);
    auto sampler = device.create_sampler({});
    const std::array<float4, 4> pixels{float4{1, 2, 3, 4}, float4{5, 6, 7, 8}, float4{9, 10, 11, 12},
                                       float4{13, 14, 15, 16}};
    require(source.upload(std::span{pixels}));
    Kernel1D copy = [](TextureRead<float4> input, TextureWrite<float4> output) {
        UInt2 coordinate = uint2{1, 0};
        UInt2 third = uint2{0, 1};
        Value<uint2> view = third;
        output.write(uint2{0, 0}, input.read(uint2{0, 0}));
        output->write(coordinate, input->read(coordinate));
        output.write(view, input.read(view));
    };
    dispatch(device, copy, source, target);
    literal_texture_ir(runes::tests::executable(copy), ir::NodeKind::texture_read);
    check_pixels(require(target.download()), pixels);
    Kernel1D sample = [](TextureRead<float4> input, SamplerRef sampler, BufferWrite<float4> output) {
        Float2 uv = float2{0.75f, 0.25f};
        Float2 third = float2{0.25f, 0.75f};
        Value<float2> view = third;
        output.write(0, input.sample_level(sampler, float2{0.25f, 0.25f}, 0.0f));
        output.write(1, input->sample_level(sampler, uv, 0.0f));
        output.write(2, input.sample_level(sampler, view, 0.0f));
    };
    dispatch(device, sample, source, sampler, samples);
    literal_texture_ir(runes::tests::executable(sample), ir::NodeKind::texture_sample_level);
    check_pixels(require(samples.download()), pixels);
    Kernel1D captured_copy = [source, target] {
        UInt2 coordinate = uint2{1, 0};
        UInt2 third = uint2{0, 1};
        Value<uint2> view = third;
        target->write(uint2{0, 0}, source->read(uint2{0, 0}));
        target->write(coordinate, source->read(coordinate));
        target->write(view, source->read(view));
    };
    dispatch(device, captured_copy);
    literal_texture_ir(runes::tests::executable(captured_copy), ir::NodeKind::texture_read);
    check_pixels(require(target.download()), pixels);
    Kernel1D captured_sample = [source, sampler, samples] {
        Float2 uv = float2{0.75f, 0.25f};
        Float2 third = float2{0.25f, 0.75f};
        Value<float2> view = third;
        samples->write(0, source->sample_level(sampler, float2{0.25f, 0.25f}, 0.0f));
        samples->write(1, source->sample_level(sampler, uv, 0.0f));
        samples->write(2, source->sample_level(sampler, view, 0.0f));
    };
    dispatch(device, captured_sample);
    literal_texture_ir(runes::tests::executable(captured_sample), ir::NodeKind::texture_sample_level);
    check_pixels(require(samples.download()), pixels);

    for (bool dynamic : {false, true}) {
        Kernel1D sample_lod = [dynamic](TextureRead<float4> texture, SamplerRef sampler) {
            Var<float> level = 0.0f;
            if (dynamic) {
                (void)texture.sample_level(sampler, float2{0, 0}, level.load());
            } else {
                (void)texture.sample_level(sampler, float2{0, 0}, 1.0f);
            }
        };
        check(!sample_lod.build_error(), "explicit and dynamic LODs should record");
        Kernel1D captured_sample_lod = [source, sampler, dynamic] {
            Var<float> level = 0.0f;
            if (dynamic) {
                (void)source->sample_level(sampler, float2{0, 0}, level.load());
            } else {
                (void)source->sample_level(sampler, float2{0, 0}, 1.0f);
            }
        };
        check(!captured_sample_lod.build_error(), "explicit and dynamic LODs should record");
    }
}

void foreign_contexts() {
    std::optional<Value<U32>> foreign_index;
    std::optional<Value<uint2>> foreign_coordinate;
    std::optional<Value<float2>> foreign_uv;
    Kernel1D first = [&] {
        UInt index = 0u;
        UInt2 coordinate = uint2{0, 0};
        Float2 uv = float2{0, 0};
        foreign_index.emplace(index);
        foreign_coordinate.emplace(coordinate);
        foreign_uv.emplace(uv);
    };
    check(!first.build_error(), "foreign-context fixture did not record");
    for (unsigned operation = 0; operation < 7; ++operation) {
        Kernel1D second = [&](BufferProxy buffer) {
            UInt collision = 0u;
            (void)collision;
            PrivateArray local;
            SharedArray shared;
            switch (operation) {
            case 0:
                (void)buffer.read(*foreign_index);
                break;
            case 1:
                buffer->write(*foreign_index, 1u);
                break;
            case 2:
                (void)buffer.atomic_fetch_add(*foreign_index, 1u);
                break;
            case 3:
                (void)local.read(*foreign_index);
                break;
            case 4:
                local.write(*foreign_index, 1u);
                break;
            case 5:
                (void)shared.read(*foreign_index);
                break;
            case 6:
                shared.write(*foreign_index, 1u);
                break;
            }
        };
        check(second.build_error() && second.build_error()->code == ErrorCode::invalid_program,
              "foreign DSL index was accepted by a resource operation");
    }
    for (unsigned operation = 0; operation < 3; ++operation) {
        Kernel1D second = [&](TextureReadWrite<float4> texture, SamplerRef sampler) {
            UInt index = 0u;
            UInt2 coordinate = uint2{0, 0};
            Float2 uv = float2{0, 0};
            (void)index;
            (void)coordinate;
            (void)uv;
            switch (operation) {
            case 0:
                (void)texture.read(*foreign_coordinate);
                break;
            case 1:
                texture.write(*foreign_coordinate, float4{});
                break;
            case 2:
                (void)texture.sample_level(sampler, *foreign_uv, 0.0f);
                break;
            }
        };
        check(second.build_error() && second.build_error()->code == ErrorCode::invalid_program,
              "foreign texture coordinate or sample UV was accepted");
    }
}
void foreign_captured_contexts(Device &device) {
    std::optional<Value<U32>> foreign_index;
    std::optional<Value<uint2>> foreign_coordinate;
    std::optional<Value<float2>> foreign_uv;
    std::optional<SamplerRef> foreign_sampler;
    Kernel1D first = [&](SamplerRef sampler) {
        UInt index = 0u;
        UInt2 coordinate = uint2{0, 0};
        Float2 uv = float2{0, 0};
        foreign_index.emplace(index);
        foreign_coordinate.emplace(coordinate);
        foreign_uv.emplace(uv);
        foreign_sampler.emplace(sampler);
    };
    check(!first.build_error(), "captured foreign-context fixture did not record");
    auto buffer = device.create_buffer<U32>(1);
    auto texture = device.create_texture2d<float4>(1, 1);
    auto sampler = device.create_sampler({});
    for (unsigned operation = 0; operation < 7; ++operation) {
        Kernel1D second = [&, buffer, texture, sampler] {
            UInt index = 0u;
            UInt2 coordinate = uint2{0, 0};
            Float2 uv = float2{0, 0};
            (void)index;
            (void)coordinate;
            (void)uv;
            switch (operation) {
            case 0:
                (void)buffer->read(*foreign_index);
                break;
            case 1:
                buffer->write(*foreign_index, 1u);
                break;
            case 2:
                (void)buffer->atomic_fetch_add(*foreign_index, 1u);
                break;
            case 3:
                (void)texture->read(*foreign_coordinate);
                break;
            case 4:
                texture->write(*foreign_coordinate, float4{});
                break;
            case 5:
                (void)texture->sample_level(sampler, *foreign_uv, 0.0f);
                break;
            case 6:
                (void)texture->sample_level(*foreign_sampler, float2{0, 0}, 0.0f);
                break;
            }
        };
        check(second.build_error() && second.build_error()->code == ErrorCode::invalid_program,
              "captured resource accepted an argument from another recording context");
    }
}
} // namespace

int main(int argc, char **argv) {
    try {
        host_bounds();
        foreign_contexts();
        auto selected = tests::create_device(argc > 1 ? argv[1] : "");
        if (!selected) {
            std::cerr << selected.error().describe() << '\n';
            return selected.error().code == ErrorCode::backend_unavailable ? 77 : 1;
        }
        buffers_and_arrays(*selected);
        captured_buffers(*selected);
        textures(*selected);
        foreign_captured_contexts(*selected);
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
