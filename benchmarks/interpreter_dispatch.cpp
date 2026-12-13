#include <runes/backends/interpreter.hpp>
#include "../examples/common/compute_workloads.hpp"
#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>

using namespace runes;
namespace {
template<class T> T require(std::expected<T, Error> r) {
    if (!r) throw std::runtime_error(r.error().describe());
    return std::move(*r);
}
void require(std::expected<void, Error> r) {
    if (!r) throw std::runtime_error(r.error().describe());
}
void check(bool ok) { if (!ok) throw std::runtime_error("benchmark output differs from host reference"); }
std::string json(std::string_view text) {
    std::string out = "\"";
    for (unsigned char c : text) {
        if (c == '"' || c == '\\') { out += '\\'; out += static_cast<char>(c); }
        else if (c < 32) { throw std::runtime_error("control character in benchmark metadata"); }
        else out += static_cast<char>(c);
    }
    return out + '"';
}
struct Case {
    std::string name;
    DispatchSize dispatch, group;
    std::function<CommandEncoder()> record;
    std::function<void()> verify;
};
Case arithmetic(Device &device, unsigned count) {
    Kernel1D kernel = [](BufferWrite<std::uint32_t> output) {
        Var<std::uint32_t> value = dispatch_id().x;
        for_(def(8u), [&](UInt) {
            const auto a = static_cast<Value<std::uint32_t>>(value.load()) + 3u;
            value.store((a * a) ^ (a + a));
        });
        output.write(dispatch_id().x, value.load());
    };
    auto out = device.create_buffer<std::uint32_t>(count);
    auto pipeline = require(device.compile(kernel));
    return {"arithmetic_" + std::to_string(count), {count,1,1}, {64,1,1},
        [=] { CommandEncoder e; require(e.dispatch(pipeline(out), count)); return e; },
        [=] {
            const auto values = require(out.download());
            for (unsigned i = 0; i < count; ++i) {
                auto expected = i;
                for (unsigned j = 0; j < 8; ++j) { const auto a = expected + 3u; expected = (a * a) ^ (a + a); }
                check(values[i] == expected);
            }
        }};
}
float4 fractal_reference(unsigned ix, unsigned iy, unsigned width, unsigned height, float4 view, unsigned limit) {
    const float cx = (float(ix) + .5f - float(width) * .5f) * view[2] + view[0];
    const float cy = (float(iy) + .5f - float(height) * .5f) * view[2] + view[1];
    float x = 0, y = 0, xx = 0, yy = 0;
    unsigned count = 0;
    while (count < limit && xx + yy <= 4.f) {
        const auto next_y = 2.f * x * y + cy;
        x = xx - yy + cx; y = next_y; xx = x*x; yy = y*y; ++count;
    }
    if (count == limit) return {.005f,.008f,.018f,1.f};
    float t = float(count % 64u) / 64.f + view[3];
    if (t >= 1.f) t -= 1.f;
    const auto s = 1.f - t;
    return {9.f*s*t*t*t,15.f*s*s*t*t,8.5f*s*s*s*t,1.f};
}
Case fractal(Device &device, bool smoke) {
    const unsigned width = smoke ? 8 : 32, height = smoke ? 6 : 24, limit = 32;
    const float4 view{-.75f,0.f,.08f,.2f};
    auto camera = device.create_uniform(view);
    auto iterations = device.create_uniform(limit);
    auto out = device.create_texture2d(width, height);
    auto pipeline = require(device.compile(examples::workloads::make_fractal_kernel(camera, iterations).with_block_size({8, 4, 1})));
    return {"fractal", {width,height,1}, {8,4,1},
        [=] { CommandEncoder e; require(e.dispatch(pipeline(out), {width,height,1})); return e; },
        [=] {
            const auto values = require(out.download());
            for (unsigned y = 0; y < height; ++y) for (unsigned x = 0; x < width; ++x) {
                const auto expected = fractal_reference(x,y,width,height,view,limit);
                for (unsigned c = 0; c < 4; ++c) check(std::isfinite(values[y*width+x][c]) &&
                    std::abs(values[y*width+x][c] - expected[c]) <= 1e-6f);
            }
        }};
}
Case reduction(Device &device, bool smoke) {
    const unsigned count = smoke ? 131 : 4099, groups = (count + 63u) / 64u;
    std::vector<std::uint32_t> input(count);
    for (unsigned i = 0; i < count; ++i) input[i] = i % 17u;
    auto source = require(device.create_buffer<std::uint32_t>(input));
    auto out = device.create_buffer<std::uint32_t>(groups);
    auto pipeline = require(device.compile(examples::workloads::make_reduction_kernel(source)));
    return {"reduction", {groups*64u,1,1}, {64,1,1},
        [=] { CommandEncoder e; require(e.dispatch(pipeline(out), groups*64u)); return e; },
        [=] {
            const auto values = require(out.download());
            for (unsigned g = 0; g < groups; ++g) {
                unsigned expected = 0;
                for (unsigned i = g*64u; i < std::min(count,(g+1u)*64u); ++i) expected += input[i];
                check(values[g] == expected);
            }
        }};
}
Case nested_barriers(Device &device, bool smoke) {
    const unsigned count = smoke ? 32 : 4096;
    Kernel1D kernel = [](BufferWrite<std::uint32_t> out) {
        set_block_size(4);
        ThreadgroupArray<std::uint32_t, 4> shared;
        const auto lane = thread_id().x;
        Var<std::uint32_t> value = dispatch_id().x;
        for_(threadgroup_id().x % 4u, [&](UInt round) {
            shared.write(lane, value.load());
            threadgroup_barrier();
            value.store(shared.read((lane + 1u) % 4u) + round + 1u);
            threadgroup_barrier();
        });
        out.write(dispatch_id().x, value.load());
    };
    auto out = device.create_buffer<std::uint32_t>(count);
    auto pipeline = require(device.compile(kernel));
    return {"nested_barriers",
            {count, 1, 1},
            {4, 1, 1},
            [=] {
                CommandEncoder e;
                require(e.dispatch(pipeline(out), count));
                return e;
            },
            [=] {
                const auto values = require(out.download());
                for (unsigned i = 0; i < count; ++i) {
                    const auto group = i / 4u, rounds = group % 4u;
                    const auto expected = group * 4u + (i % 4u + rounds) % 4u + rounds * (rounds + 1u) / 2u;
                    check(values[i] == expected);
                }
            }};
}
Case sampling(Device &device, bool smoke) {
    const unsigned width = smoke ? 9 : 65, height = smoke ? 5 : 33;
    const std::array<float4,4> texels{{{0,1,2,3},{4,5,6,7},{8,9,10,11},{12,13,14,15}}};
    auto image = device.create_texture2d(2,2);
    require(image.upload(texels));
    auto sampler = device.create_sampler({.filter = TextureFilter::linear,
        .address_u = TextureAddressMode::repeat, .address_v = TextureAddressMode::repeat});
    auto out = device.create_buffer<float4>(width*height);
    Kernel2D kernel = [](TextureRead<float4> image, SamplerRef sampler, BufferWrite<float4> out) {
        set_block_size(8, 4);
        const auto id = dispatch_id();
        const auto uv = make_float2(cast<float>(id.x % 4u) * .25f, cast<float>(id.y % 4u) * .25f);
        out.write(id.y * dispatch_size().x + id.x, image.sample_level(sampler, uv, 0.f));
    };
    auto pipeline = require(device.compile(kernel));
    return {"sampling", {width,height,1}, {8,4,1},
        [=] { CommandEncoder e; require(e.dispatch(pipeline(image,sampler,out), {width,height,1})); return e; },
        [=] {
            const auto values = require(out.download());
            for (unsigned y = 0; y < height; ++y) for (unsigned x = 0; x < width; ++x) {
                const float px = float(x%4u)*.5f-.5f, py = float(y%4u)*.5f-.5f;
                const int ix = int(std::floor(px)), iy = int(std::floor(py));
                const float fx = px-float(ix), fy = py-float(iy);
                for (unsigned c = 0; c < 4; ++c) {
                    auto get = [&](int a,int b) { return texels[((b%2+2)%2)*2+(a%2+2)%2][c]; };
                    const auto expected = (get(ix,iy)*(1-fx)+get(ix+1,iy)*fx)*(1-fy)+
                                          (get(ix,iy+1)*(1-fx)+get(ix+1,iy+1)*fx)*fy;
                    check(std::abs(values[y*width+x][c]-expected) <= 1e-6f);
                }
            }
        }};
}

Case sparse_state(Device &device, bool smoke) {
    const unsigned count = smoke ? 129 : 4099;
    Kernel1D kernel = [](BufferWrite<std::uint32_t> out) {
        const auto id = dispatch_id().x;
        Var<std::uint32_t> result = id;
        // A rare branch keeps a large expression graph but few mutable locals.
        if_(id == 0u, [&] {
            std::vector<UInt> values{id};
            values.reserve(257);
            for (unsigned step = 0; step < 256; ++step)
                values.push_back(values.back() * 1664525u + (1013904223u + step));
            result.store(values.back());
        });
        out.write(id, result.load());
    };
    auto out = device.create_buffer<std::uint32_t>(count);
    auto pipeline = require(device.compile(kernel));
    return {"sparse_state",
            {count, 1, 1},
            {64, 1, 1},
            [=] {
                CommandEncoder commands;
                require(commands.dispatch(pipeline(out), count));
                return commands;
            },
            [=] {
                const auto values = require(out.download());
                unsigned expected = 0;
                for (unsigned step = 0; step < 256; ++step) expected = expected * 1664525u + (1013904223u + step);
                check(values[0] == expected);
                for (unsigned i = 1; i < count; ++i) check(values[i] == i);
            }};
}
}
int main(int argc, char **argv) {
    try {
        bool smoke = false;
        std::optional<unsigned> requested_warmup, requested_samples;
        std::string filter;
        for (int i = 1; i < argc; ++i) {
            const std::string_view option = argv[i];
            if (option == "--smoke") { smoke = true; continue; }
            if ((option != "--warmup" && option != "--samples" && option != "--filter") || i + 1 == argc)
                throw std::runtime_error("usage: runes-interpreter-benchmark [--smoke] [--warmup N] [--samples N] [--filter TEXT]");
            const std::string_view argument = argv[++i];
            if (option == "--filter") { filter = argument; continue; }
            unsigned value{};
            const auto [end, error] = std::from_chars(argument.data(), argument.data() + argument.size(), value);
            if (error != std::errc{} || end != argument.data() + argument.size() ||
                (option == "--samples" && value == 0))
                throw std::runtime_error("invalid benchmark sample count");
            (option == "--warmup" ? requested_warmup : requested_samples) = value;
        }
        const unsigned warmup = requested_warmup.value_or(smoke ? 1 : 3);
        const unsigned samples = requested_samples.value_or(smoke ? 2 : 30);
        if (warmup > std::numeric_limits<unsigned>::max() - samples)
            throw std::runtime_error("benchmark sample count overflows");
        auto device = interpreter::create_device();
        auto stream = require(device.create_stream());
        const auto cpu = std::getenv("PROCESSOR_IDENTIFIER");
        std::cout << "{\"kind\":\"environment\",\"schema\":1,\"revision\":" << json(RUNES_BENCH_REVISION)
                  << ",\"dirty\":" << json(RUNES_BENCH_SOURCE_DIRTY) << ",\"compiler\":" << json(RUNES_BENCH_COMPILER)
                  << ",\"build\":" << json(RUNES_BENCH_BUILD_TYPE) << ",\"hardware_threads\":" << std::thread::hardware_concurrency()
                  << ",\"cpu\":" << json(cpu ? cpu : "see accompanying environment report")
                  << ",\"timing\":\"submit-to-wait; excludes recording, compilation and readback\"}\n";
        std::vector<Case> cases;
        cases.push_back(arithmetic(device,1)); cases.push_back(arithmetic(device,smoke ? 129 : 4096));
        cases.push_back(fractal(device,smoke)); cases.push_back(reduction(device,smoke)); cases.push_back(sampling(device,smoke));
        cases.push_back(nested_barriers(device,smoke));
        cases.push_back(sparse_state(device, smoke));
        std::erase_if(cases, [&](const Case &c) { return c.name.find(filter) == std::string::npos; });
        if (cases.empty()) throw std::runtime_error("no benchmark cases match the filter");
        for (const auto &c : cases) {
            std::vector<double> times;
            for (unsigned i = 0; i < warmup+samples; ++i) {
                auto encoder = c.record();
                const auto start = std::chrono::steady_clock::now();
                auto submission = require(stream.submit(std::move(encoder)));
                require(submission.wait());
                const double us = std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count();
                c.verify();
                if (i >= warmup) times.push_back(us);
            }
            auto sorted = times; std::sort(sorted.begin(),sorted.end());
            const auto n = sorted.size();
            std::cout << std::setprecision(12) << "{\"kind\":\"case\",\"name\":" << json(c.name)
                      << ",\"dispatch\":[" << c.dispatch.x << ',' << c.dispatch.y << ',' << c.dispatch.z
                      << "],\"group\":[" << c.group.x << ',' << c.group.y << ',' << c.group.z
                      << "],\"warmup\":" << warmup << ",\"verified\":true,\"median_us\":" << (sorted[(n-1)/2]+sorted[n/2])*.5
                      << ",\"p95_us\":" << sorted[static_cast<std::size_t>(std::ceil(n*.95))-1] << ",\"samples_us\":[";
            for (std::size_t i = 0; i < n; ++i) { if (i) std::cout << ','; std::cout << times[i]; }
            std::cout << "]}\n";
        }
    } catch (const std::exception &e) { std::cerr << e.what() << '\n'; return 1; }
}
