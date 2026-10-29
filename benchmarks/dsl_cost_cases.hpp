#pragma once

#include "dsl_cost_support.hpp"
#include "../examples/common/compute_workloads.hpp"
#ifdef RUNES_BENCH_GRAPHICS
#include "../examples/common/graphics_workloads.hpp"
#endif
#include <array>

namespace runes::bench {

inline Fixture arithmetic_fixture(const Device &device, unsigned count, bool temporary, bool copies = false) {
    auto input = device.create_buffer<float>(1);
    require(input.upload_at(0, 1.f));
    auto output = device.create_buffer<float>(1);
    return compute_fixture(
        [=] {
            return Kernel1D{[=](BufferRead<float> values, BufferWrite<float> result) {
                auto x = values.read(0u);
                Var<float> sum = copies ? 0.f : 2.f;
                for (unsigned i = 0; i < count; ++i) {
                    if (copies) {
                        if (temporary) {
                            auto copy = x;
                            sum.store(sum.load() + (copy));
                        } else {
                            Value<float> view = x;
                            sum.store(sum.load() + (view));
                        }
                    } else {
                        if (temporary) {
                            auto next = sum.load() + x;
                            auto copied = next;
                            sum.store(copied);
                        } else {
                            sum += x;
                        }
                    }
                }
                result.write(0u, sum.load());
            }};
        },
        [=](const Device &d, const auto &k) {
            dispatch(d, k, {1, 1, 1}, {1, 1, 1}, input, output);
            return verified({require(output.download_at(0))}, {double(count + (copies ? 0u : 2u))});
        });
}

inline Fixture multi_texture_fixture(const Device &device, unsigned count, unsigned repeats) {
    std::vector<Texture2D<float4>> textures;
    for (unsigned i = 0; i < count; ++i) {
        auto image = device.create_texture2d<float4>(1, 1);
        const std::array pixels{float4{float(i + 1), 1.f, 2.f, 3.f}};
        require(image.upload(pixels));
        textures.push_back(std::move(image));
    }
    auto sampler = device.create_sampler();
    auto output = device.create_buffer<float4>(1);
    return compute_fixture(
        [=] {
            return Kernel1D{[=](BufferWrite<float4> out) {
                Var<float4> sum = float4{};
                for (unsigned repeat = 0; repeat < repeats; ++repeat) {
                    for (unsigned i = 0; i < count; ++i) {
                        if (i % 2 == 0)
                            sum += textures[i]->read(uint2{0, 0});
                        else
                            sum += textures[i]->sample_level(sampler, float2{.5f, .5f}, 0.f);
                    }
                }
                out.write(0u, sum.load());
            }};
        },
        [=](const Device &d, const auto &kernel) {
            dispatch(d, kernel, {1, 1, 1}, {1, 1, 1}, output);
            const auto value = require(output.download_at(0));
            const double reads = double(count) * repeats;
            return verified({value[0], value[1], value[2], value[3]},
                            {reads * (count + 1) / 2, reads, reads * 2, reads * 3},
                            "distinct textures alternate direct reads and sampling; exact texel sum");
        });
}

inline Fixture callable_fixture(const Device &device, unsigned count, unsigned depth, bool calls) {
    auto input = device.create_buffer<float>(1);
    require(input.upload_at(0, 1.f));
    auto output = device.create_buffer<float>(1);
    const auto start = Clock::now();
    Callable<float(float)> helper;
    if (calls) {
        helper = [](Float x) { return x + 1.f; };
        for (unsigned i = 1; i < depth; ++i) {
            helper = Callable<float(float)>{[previous = helper](Float x) { return previous(x) + 1.f; }};
        }
    }
    const auto setup = microseconds(Clock::now() - start);
    return compute_fixture(
        [=] {
            return Kernel1D{[=](BufferRead<float> values, BufferWrite<float> result) {
                Var<float> x = values.read(0u);
                for (unsigned i = 0; i < count; ++i) {
                    if (calls)
                        x.store(helper(x.load()));
                    else
                        for (unsigned j = 0; j < depth; ++j) x.store(x.load() + (1.f));
                }
                result.write(0u, x.load());
            }};
        },
        [=](const Device &d, const auto &k) {
            dispatch(d, k, {1, 1, 1}, {1, 1, 1}, input, output);
            return verified({require(output.download_at(0))}, {double(1u + count * depth)});
        },
        calls ? setup : 0);
}

using SixFields = Struct<float, float, float, float, float4, float2x2>;
inline SixFields copy_fields(const SixFields &v) {
    return make_struct(v.get<0>(), v.get<1>(), v.get<2>(), v.get<3>(), v.get<4>(), v.get<5>());
}
inline Fixture struct_fixture(const Device &device, unsigned count, bool calls) {
    auto output = device.create_buffer<float>(12);
    float2x2 matrix{};
    matrix.columns[0] = float2{9.f, 10.f};
    matrix.columns[1] = float2{11.f, 12.f};
    auto matrices = device.create_buffer<float2x2>(1);
    require(matrices.upload_at(0, matrix));
    const auto start = Clock::now();
    Callable<SixFields(SixFields)> identity;
    if (calls) identity = [](SixFields value) { return value; };
    const auto setup = microseconds(Clock::now() - start);
    return compute_fixture(
        [=] {
            return Kernel1D{[=](BufferRead<float2x2> input, BufferWrite<float> out) {
                std::optional<SixFields> value;
                value.emplace(make_struct(1.f, 2.f, 3.f, 4.f, Float4{float4{5, 6, 7, 8}}, input.read(0u)));
                for (unsigned i = 0; i < count; ++i) {
                    if (calls)
                        value.emplace(identity(*value));
                    else
                        value.emplace(copy_fields(*value));
                }
                out.write(0u, value->get<0>());
                out.write(1u, value->get<1>());
                out.write(2u, value->get<2>());
                out.write(3u, value->get<3>());
                [&]<std::size_t... I>(std::index_sequence<I...>) {
                    (out.write(static_cast<unsigned>(4 + I), dsl::extract<I>(value->get<4>())), ...);
                }(std::make_index_sequence<4>{});
                auto first = dsl::extract<0>(value->get<5>()), second = dsl::extract<1>(value->get<5>());
                out.write(8u, dsl::extract<0>(first));
                out.write(9u, dsl::extract<1>(first));
                out.write(10u, dsl::extract<0>(second));
                out.write(11u, dsl::extract<1>(second));
            }};
        },
        [=](const Device &d, const auto &k) {
            dispatch(d, k, {1, 1, 1}, {1, 1, 1}, matrices, output);
            auto values = require(output.download());
            return verified({values.begin(), values.end()}, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12});
        },
        calls ? setup : 0);
}

inline Fixture fractal_fixture(const Device &device) {
    const float4 view{-0.5f, 0.f, .125f, 0.f};
    constexpr unsigned width = 8, height = 8, maximum = 32;
    auto camera = device.create_uniform(view);
    auto limit = device.create_uniform(maximum);
    auto output = device.create_texture2d<float4>(width, height);
    return compute_fixture([=] { return examples::workloads::make_fractal_kernel(camera, limit); },
                           [=](const Device &d, const auto &k) {
                               dispatch(d, k, {width, height, 1}, {1, 1, 1}, output);
                               const auto pixels = require(output.download());
                               std::vector<double> actual, expected;
                               for (unsigned j = 0; j < height; ++j)
                                   for (unsigned i = 0; i < width; ++i) {
                                       const float cx = (float(i) + .5f - float(width) * .5f) * view[2] + view[0];
                                       const float cy = (float(j) + .5f - float(height) * .5f) * view[2] + view[1];
                                       float x = 0, y = 0, xx = 0, yy = 0;
                                       unsigned count = 0;
                                       while (count < maximum && xx + yy <= 4.f) {
                                           const float next_y = 2.f * x * y + cy;
                                           x = xx - yy + cx;
                                           y = next_y;
                                           xx = x * x;
                                           yy = y * y;
                                           ++count;
                                       }
                                       float4 color{.005f, .008f, .018f, 1.f};
                                       if (count != maximum) {
                                           float t = float(count % 64) / 64.f + view[3];
                                           if (t >= 1) t -= 1;
                                           float s = 1.f - t;
                                           color = float4{9.f * s * t * t * t, 15.f * s * s * t * t,
                                                          8.5f * s * s * s * t, 1.f};
                                       }
                                       for (unsigned c = 0; c < 4; ++c) {
                                           actual.push_back(pixels[j * width + i][c]);
                                           expected.push_back(color[c]);
                                       }
                                   }
                               return verified(std::move(actual), std::move(expected),
                                               "8x8 fractal pixels against independent FP32 host reference");
                           });
}

inline Fixture reduction_fixture(const Device &device) {
    constexpr unsigned count = 137;
    std::vector<std::uint32_t> input_values(count);
    for (unsigned i = 0; i < count; ++i) input_values[i] = i + 1;
    auto input = require(device.create_buffer<std::uint32_t>(std::span<const std::uint32_t>{input_values}));
    auto output = device.create_buffer<std::uint32_t>(3);
    return compute_fixture([=] { return examples::workloads::make_reduction_kernel(input); },
                           [=](const Device &d, const auto &k) {
                               dispatch(d, k, {192, 1, 1}, {64, 1, 1}, output);
                               auto values = require(output.download());
                               std::vector<double> expected(3);
                               std::uint64_t host_total = 0, device_total = 0;
                               for (unsigned i = 0; i < count; ++i) {
                                   expected[i / 64] += input_values[i];
                                   host_total += input_values[i];
                               }
                               for (auto value : values) device_total += value;
                               check(host_total == device_total,
                                     "integer reduction total differs from uint64 host sum");
                               return verified({values.begin(), values.end()}, std::move(expected),
                                               "137 integer inputs, three partials and exact uint64 host total");
                           });
}

#ifdef RUNES_BENCH_GRAPHICS
inline Fixture graphics_fixture(const Device &device) {
    using namespace examples::workloads;
    auto image = device.create_texture2d<float4>(2, 1);
    const std::array<float4, 2> pixels{{{1, 0, 0, 1}, {0, 1, 0, 1}}};
    require(image.upload(pixels));
    auto sampler = device.create_sampler();
    auto tint = device.create_uniform(float4{.5f, .75f, 1.f, 1.f});
    // A graphics extension owns its own weak pipeline cache. Recreating the
    // facade per compile would silently turn every alleged hit into a miss.
    std::optional<graphics::Device> native_graphics;
    if (device.capabilities().native_graphics) native_graphics = require(graphics::create_device(device));
    return {[=] {
        const auto start = Clock::now();
        auto vertex = make_textured_vertex_shader();
        auto fragment = make_textured_fragment_shader(image, sampler, tint);
        const auto elapsed = microseconds(Clock::now() - start);
        if (vertex.build_error()) throw std::runtime_error{vertex.build_error()->describe()};
        if (fragment.build_error()) throw std::runtime_error{fragment.build_error()->describe()};
        Program p;
        p.construction_us = elapsed;
        p.recorded = {vertex.recorded_ir_ptr(), fragment.recorded_ir_ptr()};
        p.flat = {vertex.ir_ptr(), fragment.ir_ptr()};
        p.capture_count = vertex.captures().size() + fragment.captures().size();
        p.layout = textured_vertex_layout();
        p.compile = [vertex, fragment, native_graphics](const Device &) {
            if (!native_graphics) throw std::runtime_error{"native graphics compiler is unavailable"};
            const auto &graphics = *native_graphics;
            auto layout = textured_vertex_layout();
            const auto start = Clock::now();
            auto result = graphics.compile<TexturedVertex>(vertex, fragment, std::move(layout));
            const auto elapsed = microseconds(Clock::now() - start);
            auto pipeline = require(std::move(result));
            return Compiled{std::make_shared<decltype(pipeline)>(std::move(pipeline)), elapsed};
        };
        p.verify = [vertex, fragment](const Device &d) -> Verification {
            if (!d.capabilities().native_graphics)
                return {
                    std::nullopt, "no raster execution on Interpreter; linked offline codegen is validated", {}, {}};
            auto graphics = require(graphics::create_device(d));
            auto pipeline = require(graphics.compile<TexturedVertex>(vertex, fragment, textured_vertex_layout()));
            auto vertices = graphics.create_vertex_buffer<TexturedVertex>(textured_vertices);
            auto indices = graphics.create_index_buffer<std::uint16_t>(triangle_indices);
            auto target = graphics.create_render_target(32, 32);
            graphics::RenderEncoder render;
            require(render.begin_pass(target));
            require(render.draw_indexed(pipeline.bind(vertices, indices), 3));
            require(render.end_pass());
            auto submission = require(graphics.submit(std::move(render)));
            require(submission.wait());
            const auto pixels = require(target.texture().download());
            std::vector<double> actual;
            for (auto position : {16u * 32u + 12u, 16u * 32u + 20u, 1u * 32u + 1u}) {
                for (unsigned c = 0; c < 4; ++c) actual.push_back(pixels[position][c]);
            }
            return verified(std::move(actual), {.5, 0, 0, 1, 0, .75, 0, 1, 0, 0, 0, 1},
                            "native textured triangle interior samples with captured tint");
        };
        return p;
    }};
}
#endif

inline std::vector<Workload> workloads(bool smoke) {
    std::vector<Workload> result;
    for (auto count : (smoke ? std::vector<unsigned>{4} : std::vector<unsigned>{8, 32, 128})) {
        result.push_back({"multi_texture", "mixed_read_sample", {}, count, 0,
                          [=](const Device &d) { return multi_texture_fixture(d, count, smoke ? 2u : 16u); }});
    }
    for (auto count : (smoke ? std::vector<unsigned>{8} : std::vector<unsigned>{64, 512, 4096})) {
        for (bool temporary : {false, true}) {
            result.push_back({"arithmetic", temporary ? "explicit_value_copy" : "compound_assignment",
                              "arithmetic/" + std::to_string(count), count, 0,
                              [=](const Device &d) { return arithmetic_fixture(d, count, temporary); }});
            result.push_back({"readonly_reuse", temporary ? "inferred_value_copy" : "explicit_value_copy",
                              "readonly_reuse/" + std::to_string(count), count, 0,
                              [=](const Device &d) { return arithmetic_fixture(d, count, temporary, true); }});
        }
    }
    for (auto count : (smoke ? std::vector<unsigned>{2} : std::vector<unsigned>{1, 8, 64})) {
        for (auto depth : (smoke ? std::vector<unsigned>{2} : std::vector<unsigned>{1, 4})) {
            for (bool calls : {false, true})
                result.push_back({"callable", calls ? "device_function" : "handwritten",
                                  "callable/" + std::to_string(count) + "/" + std::to_string(depth), count, depth,
                                  [=](const Device &d) { return callable_fixture(d, count, depth, calls); }});
        }
        for (bool calls : {false, true})
            result.push_back({"struct", calls ? "device_function" : "handwritten", "struct/" + std::to_string(count),
                              count, 0, [=](const Device &d) { return struct_fixture(d, count, calls); }});
    }
    result.push_back({"fractal", "shared_example_factory", {}, 64, 0, fractal_fixture});
    result.push_back({"reduction", "shared_example_factory", {}, 137, 0, reduction_fixture});
#ifdef RUNES_BENCH_GRAPHICS
    result.push_back({"textured_triangle", "shared_example_factory", {}, 32, 0, graphics_fixture});
#endif
    return result;
}

} // namespace runes::bench
