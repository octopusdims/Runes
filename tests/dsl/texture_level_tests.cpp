#include "../common/backend_device.hpp"
#include <array>
#include <cmath>
#include <iostream>
#ifdef RUNES_TEST_SPIRV
#include <runes/codegen/spirv.hpp>
#endif
#ifdef RUNES_TEST_MSL
#include <runes/codegen/msl.hpp>
#endif

using namespace runes;
namespace {
template<class T> T require(std::expected<T, Error> value) {
    if (!value) throw std::runtime_error(value.error().describe());
    if constexpr (!std::is_void_v<T>) return std::move(*value);
}
void check(bool valid, const char *message) {
    if (!valid) throw std::runtime_error{message};
}
float4 pixel(float x) { return {x, 2.f*x, 3.f*x, 1.f}; }
void expect(float4 got, float x) {
    for (unsigned c = 0; c < 4; ++c)
        if (!(std::abs(got[c] - pixel(x)[c]) < 1e-4f))
            throw std::runtime_error{"texture sample expected " + std::to_string(x) + ", got " + std::to_string(got[0])};
}
template<class Pipeline, class... Args> auto launch(Device &d, Pipeline &p, unsigned count, Args &&...args) {
    CommandEncoder commands;
    require(commands.dispatch(p(std::forward<Args>(args)...), count));
    return require(d.submit(std::move(commands))).wait();
}
void test(Device device, bool reference) {
    const std::array row{pixel(0.f), pixel(3.f), pixel(6.f)};
    const auto chain = generate_mip_chain(3, 1, row);
    check(chain.size() == 2, "mip chain length");
    expect(chain.back().front(), 3.f);
    for (auto count : {0u, 4u}) {
        try {
            (void)device.create_texture2d<float4>(5, 3, count);
            throw std::runtime_error{"accepted invalid mip count"};
        } catch (const std::invalid_argument &) {}
    }
    auto image = device.create_texture2d<float4>(5, 3, 3);
    check(image.width(1) == 2 && image.height(1) == 1 && image.mip_count() == 3, "mip extent");
    check(!image.upload_level(3, row) && !image.upload_level(1, row) && !image.download_level(3),
          "invalid level transfer accepted");
    require(image.upload(std::vector<float4>(15, pixel(1))));
    require(image.upload_level(1, std::array{pixel(2), pixel(4)}));
    require(image.upload_level(2, std::array{pixel(7)}));
    expect(require(image.download())[3], 1);
    expect(require(image.download_level(1))[1], 4);
    expect(require(image.download_level(2))[0], 7);
    const std::array lods{-1.f, 0.f, .25f, 1.f, 1.75f, 2.f, 20.f};
    auto levels = require(device.create_buffer<float>(std::span{lods}));
    auto out = device.create_buffer<float4>(lods.size());
    auto linear = device.create_sampler({.filter = TextureFilter::linear, .address_u = TextureAddressMode::repeat,
                                         .mip_filter = TextureFilter::linear});
    auto nearest = device.create_sampler();
    Kernel1D sample = [](TextureRead<float4> tex, SamplerRef sampler, BufferRead<float> lod, BufferWrite<float4> result) {
        const auto i = dispatch_id().x;
        result.write(i, tex.sample_level(sampler, float2{0.f, .5f}, lod.read(i)));
    };
    for (bool opt : {false, true}) {
        auto p = require(device.compile(sample, {.optimize_ir = opt}));
        for (bool blend : {false, true}) {
            require(launch(device, p, unsigned(lods.size()), image, blend ? linear : nearest, levels, out));
            const auto got = require(out.download());
            const auto answer = blend ? std::array{1.f,1.f,1.5f,3.f,6.f,7.f,7.f} : std::array{1.f,1.f,1.f,2.f,7.f,7.f,7.f};
            for (unsigned i = 0; i < answer.size(); ++i) expect(got[i], answer[i]);
        }
    }
    const auto caps = device.texture_table_features();
    if (!caps.enabled) {
        auto missing = device.create_texture_table(std::array{image});
        check(!missing && missing.error().code == ErrorCode::unsupported, "missing table feature diagnostics");
        // Raw IR has no captured resources. Its signature must still require table support.
        auto reference_device = interpreter::create_device();
        auto table = require(reference_device.create_texture_table(
            std::array{reference_device.create_texture2d<float4>(1, 1)}));
        Kernel1D inspect = [table](SamplerRef sampler, BufferWrite<float4> dst) {
            dst.write(0u, table->sample_level(0u, sampler, float2{}, 0.f));
        };
        auto entry = require(RecordedEntry::create(inspect.recording()));
        auto raw = require(Kernel::create(entry.ir_function()));
        auto unsupported = device.compile(raw);
        check(!unsupported && unsupported.error().code == ErrorCode::unsupported,
              "backend compiled raw IR containing an unsupported table");
        return;
    }
    check(caps.supported && caps.max_count >= 2 && !device.create_texture_table({}), "table capabilities");
    check(!device.create_texture_table(std::array{image, Texture2D<float4>{}}), "empty texture was accepted");
    auto other = runes::interpreter::create_device();
    check(!device.create_texture_table(std::array{image, other.create_texture2d<float4>(1,1)}), "mixed devices");
    auto table = [&] {
        auto second = device.create_texture2d<float4>(1, 1);
        require(second.upload(std::array{pixel(9)}));
        return require(device.create_texture_table(std::array{image, second}));
    }();
    Callable lookup = [table, linear](UInt i) -> Float4 {
        return table->sample_level_or(i, linear, float2{.5f,.5f}, 1.f, pixel(-1));
    };
    Kernel1D indexed = [lookup](BufferWrite<float4> result) {
        const auto i = dispatch_id().x;
        result.write(i, lookup(i % 3u));
    };
    if (indexed.build_error()) throw std::runtime_error{indexed.build_error()->describe()};
    auto entry = require(RecordedEntry::create(indexed.recording()));
#ifdef RUNES_TEST_SPIRV
    auto spirv = require(codegen::compile_spirv(entry.ir_function()));
    check(spirv.assembly.find("NonUniform") != std::string::npos, "SPIR-V missing NonUniform");
#endif
#ifdef RUNES_TEST_MSL
    (void)require(codegen::compile_msl(entry.ir_function()));
#endif
    for (bool opt : {false, true}) {
        auto p = require(device.compile(indexed, {.optimize_ir = opt}));
        require(launch(device, p, 6u, out));
        const auto got = require(out.download());
        for (unsigned i = 0; i < 6; ++i) expect(got[i], std::array{3.f,9.f,-1.f}[i%3u]);
    }
    Kernel1D conflict = [table, linear](TextureWrite<float4> dest) {
        dest.write(uint2{}, table->sample_level(0u, linear, float2{}, 0.f));
    };
    auto p = require(device.compile(conflict));
    CommandEncoder enc;
    check(!enc.dispatch(p(image), 1u), "writable alias of table member accepted");
    if (reference) {
        Kernel1D bad = [table, linear](BufferWrite<float4> result) {
            result.write(0u, table->sample_level(2u, linear, float2{}, 0.f));
        };
        auto invalid = require(device.compile(bad));
        auto status = launch(device, invalid, 1, out);
        check(!status && status.error().code == ErrorCode::out_of_bounds, "invalid table index not diagnosed");
    }
    std::cout << "Texture table tests passed on " << device.name() << '\n';
}
} // namespace

int main(int argc, char **argv) try {
    auto device = runes::tests::create_device(argc > 1 ? argv[1] : "");
    if (!device && device.error().code == ErrorCode::backend_unavailable) return 77;
    test(require(std::move(device)), argc < 2);
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
