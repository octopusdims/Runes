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
            dispatch(d, k, {1, 1, 1}, input, output);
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
                Var sum = float4{};
                for (unsigned repeat = 0; repeat < repeats; ++repeat) {
                    for (unsigned i = 0; i < count; ++i) {
                        if (i % 2 == 0)
                            sum += textures[i]->read(uint2{0, 0});
                        else
                            sum += textures[i]->sample_level(sampler, float2{.5f, .5f}, 0.f);
                    }
                }
                out.write(0u, sum);
            }};
        },
        [=](const Device &d, const auto &kernel) {
            dispatch(d, kernel, {1, 1, 1}, output);
            const auto value = require(output.download_at(0));
            const double reads = double(count) * repeats;
            return verified({value[0], value[1], value[2], value[3]},
                            {reads * (count + 1) / 2, reads, reads * 2, reads * 3},
                            "distinct textures alternate direct reads and sampling; exact texel sum");
        });
}

enum class HelperBody { nested, arithmetic, cold_branch, mixed_branch };
inline Fixture callable_fixture(const Device &device, unsigned count, unsigned depth, bool calls,
                                std::optional<CallPolicy> policy = {}, HelperBody body = HelperBody::nested) {
    auto input = device.create_buffer<float>(1);
    require(input.upload_at(0, 1.f));
    auto output = device.create_buffer<float>(1);
    const auto start = Clock::now();
    Callable<float(float)> helper;
    if (body != HelperBody::nested) {
        // Arithmetic depth inside one helper, independent of call count.
        // Exact for all measured inputs, with the same host oracle as +depth.
        helper = [depth, body](Float x) {
            Var y = x;
            const auto expensive = [&] {
                for (unsigned i = 0; i < depth; ++i) y = (y * .5f + .5f) * 2.f;
            };
            if (body == HelperBody::arithmetic) {
                expensive();
            } else {
                // Runtime buffer input keeps the cold arm reachable. On 4096
                // lanes the mixed case starts with about half on either path.
                const float threshold = body == HelperBody::cold_branch ? 0.f : 2048.f;
                if_else(x < threshold, expensive, [&] { y += static_cast<float>(depth); });
            }
            return y.load();
        };
    } else if (calls) {
        helper = [](Float x) { return x + 1.f; };
        for (unsigned i = 1; i < depth; ++i) {
            helper = Callable<float(float)>{[previous = helper](Float x) { return previous(x) + 1.f; }};
        }
    }
    const auto setup = microseconds(Clock::now() - start);
    return compute_fixture(
        [=] {
            return Kernel1D{[=](BufferRead<float> values, BufferWrite<float> result) {
                Var x = values.read(0u);
                if (policy) x += dsl::cast<float>(dispatch_id().x);
                for (unsigned i = 0; i < count; ++i) {
                    if (calls)
                        x = helper(x);
                    else
                        for (unsigned j = 0; j < depth; ++j) x += 1.f;
                }
                if (policy)
                    result.write(dispatch_id().x, x);
                else
                    result.write(0u, x);
            }};
        },
        [=](const Device &d, const auto &k) {
            dispatch(d, k, policy.value_or(CallPolicy::Auto), {1, 1, 1}, input, output);
            return verified({require(output.download_at(0))}, {double(1u + count * depth)});
        },
        calls ? setup : 0, policy,
        [input](const Device &d, const auto &k, CallPolicy p, const Options &o, Result &r) {
            measure_policy_dispatch(d, k, p, o, r, input);
        });
}

using SixFields = Struct<float, float, float, float, float4, float2x2>;
inline SixFields copy_fields(const SixFields &v) {
    return make_struct(v.get<0>(), v.get<1>(), v.get<2>(), v.get<3>(), v.get<4>(), v.get<5>());
}
inline SixFields advance_fields(const SixFields &v) {
    return make_struct(v.get<0>() + 1.f, v.get<1>(), v.get<2>(), v.get<3>(), v.get<4>(), v.get<5>());
}
inline Fixture struct_fixture(const Device &device, unsigned count, bool calls, unsigned depth = 0,
                              std::optional<CallPolicy> policy = {}) {
    auto output = device.create_buffer<float>(12);
    float2x2 matrix{};
    matrix.columns[0] = float2{9.f, 10.f};
    matrix.columns[1] = float2{11.f, 12.f};
    auto matrices = device.create_buffer<float2x2>(1);
    require(matrices.upload_at(0, matrix));
    const auto start = Clock::now();
    Callable<SixFields(SixFields)> helper;
    if (calls) {
        helper = [depth](SixFields value) { return depth ? advance_fields(value) : value; };
        for (unsigned i = 1; i < depth; ++i) {
            helper = Callable<SixFields(SixFields)>{
                [previous = helper](SixFields value) { return advance_fields(previous(value)); }};
        }
    }
    const auto setup = microseconds(Clock::now() - start);
    return compute_fixture(
        [=] {
            return Kernel1D{[=](BufferRead<float2x2> input, BufferWrite<float> out) {
                std::optional<SixFields> value;
                const auto seed = policy ? dsl::cast<float>(dispatch_id().x) + 1.f : Float{1.f};
                value.emplace(make_struct(seed, 2.f, 3.f, 4.f, Float4{float4{5, 6, 7, 8}}, input.read(0u)));
                for (unsigned i = 0; i < count; ++i) {
                    if (calls)
                        value.emplace(helper(*value));
                    else
                        value.emplace(copy_fields(*value));
                }
                std::optional<UInt> base;
                if (policy) base.emplace(dispatch_id().x * 12u);
                const auto write = [&](unsigned offset, auto field) {
                    if (base)
                        out.write(*base + offset, field);
                    else
                        out.write(offset, field);
                };
                write(0u, value->get<0>());
                write(1u, value->get<1>());
                write(2u, value->get<2>());
                write(3u, value->get<3>());
                [&]<std::size_t... I>(std::index_sequence<I...>) {
                    (write(static_cast<unsigned>(4 + I), dsl::extract<I>(value->get<4>())), ...);
                }(std::make_index_sequence<4>{});
                auto first = dsl::extract<0>(value->get<5>()), second = dsl::extract<1>(value->get<5>());
                write(8u, first.x);
                write(9u, first.y);
                write(10u, second.x);
                write(11u, second.y);
            }};
        },
        [=](const Device &d, const auto &k) {
            dispatch(d, k, policy.value_or(CallPolicy::Auto), {1, 1, 1}, matrices, output);
            auto values = require(output.download());
            return verified({values.begin(), values.end()}, {double(1u + count * depth), 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12});
        },
        calls ? setup : 0, policy,
        [matrices](const Device &d, const auto &k, CallPolicy p, const Options &o, Result &r) {
            measure_policy_dispatch(d, k, p, o, r, matrices);
        });
}

inline Fixture fractal_fixture(const Device &device) {
    const float4 view{-0.5f, 0.f, .125f, 0.f};
    constexpr unsigned width = 8, height = 8, maximum = 32;
    auto camera = device.create_uniform(view);
    auto limit = device.create_uniform(maximum);
    auto output = device.create_texture2d<float4>(width, height);
    return compute_fixture([=] { return examples::workloads::make_fractal_kernel(camera, limit); },
                           [=](const Device &d, const auto &k) {
                               dispatch(d, k, {width, height, 1}, output);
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
                               dispatch(d, k, {192, 1, 1}, output);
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
        p.recorded = {vertex.ast_ptr(), fragment.ast_ptr()};
        p.flat = {vertex.ir_ptr(), fragment.ir_ptr()};
        p.capture_count = vertex.captures().size() + fragment.captures().size();
        p.layout = graphics::vertex_layout<TexturedVertex>();
        p.compile = [vertex, fragment, native_graphics](const Device &) {
            if (!native_graphics) throw std::runtime_error{"native graphics compiler is unavailable"};
            const auto &graphics = *native_graphics;
            auto layout = graphics::vertex_layout<TexturedVertex>();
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
            auto pipeline = require(graphics.compile(vertex, fragment));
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
    // Identical graphs and inputs across all policies. Use Inline as the
    // baseline, and verify each implementation against a host reference too.
    for (auto count : (smoke ? std::vector<unsigned>{4} : std::vector<unsigned>{1, 8, 64})) {
        for (auto depth : (smoke ? std::vector<unsigned>{2} : std::vector<unsigned>{1, 4})) {
            const auto key = "/" + std::to_string(count) + "/" + std::to_string(depth);
            for (auto policy : {CallPolicy::Inline, CallPolicy::Auto, CallPolicy::Preserve}) {
                const auto variant = policy == CallPolicy::Inline ? "Inline" :
                                     policy == CallPolicy::Auto ? "Auto" : "Preserve";
                result.push_back({"call_policy_scalar", variant, "call_policy_scalar" + key, count, depth,
                                  [=](const Device &d) { return callable_fixture(d, count, depth, true, policy); }});
                result.push_back({"call_policy_struct", variant, "call_policy_struct" + key, count, depth,
                                  [=](const Device &d) { return struct_fixture(d, count, true, depth, policy); }});
            }
        }
    }
    for (auto count : (smoke ? std::vector<unsigned>{8} : std::vector<unsigned>{8, 32})) {
        for (auto depth : (smoke ? std::vector<unsigned>{16} : std::vector<unsigned>{16, 32})) {
            for (auto body : {HelperBody::arithmetic, HelperBody::cold_branch, HelperBody::mixed_branch}) {
                const std::string name = body == HelperBody::arithmetic ? "call_policy_arithmetic" :
                                         body == HelperBody::cold_branch ? "call_policy_cold_branch" :
                                                                          "call_policy_mixed_branch";
                const auto key = name + "/" + std::to_string(count) + "/" + std::to_string(depth);
                for (auto policy : {CallPolicy::Inline, CallPolicy::Auto, CallPolicy::Preserve}) {
                    const auto variant = policy == CallPolicy::Inline ? "Inline" :
                                         policy == CallPolicy::Auto ? "Auto" : "Preserve";
                    result.push_back({name, variant, key, count, depth,
                                      [=](const Device &d) { return callable_fixture(d, count, depth, true, policy, body); }});
                }
            }
        }
    }
    result.push_back({"fractal", "shared_example_factory", {}, 64, 0, fractal_fixture});
    result.push_back({"reduction", "shared_example_factory", {}, 137, 0, reduction_fixture});
#ifdef RUNES_BENCH_GRAPHICS
    result.push_back({"textured_triangle", "shared_example_factory", {}, 32, 0, graphics_fixture});
#endif
    return result;
}

} // namespace runes::bench
