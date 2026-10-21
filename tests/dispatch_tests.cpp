#include "backend_device.hpp"
#include <runes/codegen/msl.hpp>
#include <array>
#include <iostream>
#include <stdexcept>
#include <vector>

using namespace runes;
namespace {
void check(bool condition, const char *message) {
    if (!condition) throw std::runtime_error(message);
}
template <typename T> T require(std::expected<T, Error> value) {
    if (!value) throw std::runtime_error(value.error().describe());
    return std::move(*value);
}
void require(std::expected<void, Error> value) {
    if (!value) throw std::runtime_error(value.error().describe());
}
void contracts() {
    Kernel1D duplicate = [] { dispatch(dispatch_id().x, [] {}, dispatch_case(7u, [] {}), dispatch_case(7u, [] {})); };
    check(duplicate.build_error().has_value() &&
              duplicate.build_error()->message.find("tags must be unique") != std::string::npos,
          "duplicate dispatch tags accepted");
    Kernel1D duplicate_range = [] {
        auto function = [] {};
        const std::array candidates{dispatch_case(7u, function), dispatch_case(7u, function)};
        dispatch(dispatch_id().x, [] {}, std::span{candidates});
    };
    check(duplicate_range.build_error().has_value(), "duplicate host-table tags accepted");
    unsigned recorded = 0;
    Kernel1D each_once = [&](BufferWrite<float> out) {
        out.write(0u, dispatch(
                          dispatch_id().x,
                          [&] {
                              ++recorded;
                              return def(-1.f);
                          },
                          dispatch_case(7u,
                                        [&] {
                                            ++recorded;
                                            return def(2.f);
                                        }),
                          dispatch_case(9u, [&] {
                              ++recorded;
                              return def(3.f);
                          })));
    };
    check(!each_once.build_error() && recorded == 3u, "dispatch did not record each body once");
    require(codegen::compile_msl(each_once.ir_function()));

    const auto registry = [] {
        const std::array tags{7u, 7u};
        return DispatchCandidates{std::span<const unsigned>{tags}};
    }(); // Own the candidate identities after the source span expires.
    recorded = 0;
    Kernel1D selected = [&](BufferWrite<unsigned> out) {
        out.write(0u, dispatch(dispatch_id().x, registry, [&] { ++recorded; return def(11u); },
                               dispatch_case(7u, [&] { ++recorded; return def(17u); }),
                               dispatch_case(9u, []() -> UInt {
                                   throw std::runtime_error("unregistered implementation was recorded");
                               })));
    };
    check(!selected.build_error() && recorded == 2, "registry recorded an absent implementation or lost default");
    check(selected.recorded_ir().dispatch_cases.size() == 1 &&
              selected.recorded_ir().dispatch_cases.front().tag == 7,
          "recorded graph lost finite candidate identity");
    auto malformed = selected.recorded_ir();
    malformed.dispatch_cases.front().tag = 9u;
    check(!ir::validate_recorded(malformed), "candidate metadata disagreed with its recorded test");
    require(codegen::compile_msl(selected.ir_function()));
}
void execution(Device &device) {
    const std::array tags{0u, 3u, 9u, 17u, 0xffffffffu, 3u, 9u};
    auto input = require(device.create_buffer<std::uint32_t>(std::span{tags}));
    auto output = device.create_buffer<uint4>(tags.size());
    Kernel1D kernel = [](BufferRead<std::uint32_t> in, BufferWrite<uint4> out) {
        const auto i = dispatch_id().x, tag = in.read(i);
        Var<std::uint32_t> calls = 0u;
        auto value = dispatch(
            tag,
            [&] {
                calls.store(calls.load() + 1u);
                return def(100u);
            },
            dispatch_case(3u,
                          [&] {
                              calls.store(calls.load() + 1u);
                              return def(30u);
                          }),
            dispatch_case(9u, [&] {
                calls.store(calls.load() + 1u);
                return def(90u);
            }));
        // A sole candidate must still discriminate an unmatched device tag.
        Var<std::uint32_t> single = 0u;
        dispatch(tag, [&] { single.store(7u); }, dispatch_case(3u, [&] { single.store(3u); }));
        const auto empty = dispatch(tag, [] { return def(11u); });
        auto candidate = [&](unsigned value) { return [value] { return def(value); }; };
        const std::array table{dispatch_case(3u, candidate(30u)), dispatch_case(9u, candidate(90u))};
        const auto ranged = dispatch(tag, [] { return def(100u); }, std::span{table});
        // Exercise host-sized tables alongside heterogeneous variadic callbacks.
        out.write(i, make_uint4(value, calls.load(), single.load(), empty + ranged));
    };
    check(!kernel.build_error(), "typed dispatch recording failed");
    auto shader = require(device.compile(kernel));
    CommandEncoder commands;
    require(commands.dispatch(shader(input, output), static_cast<unsigned>(tags.size()), 1u));
    require(require(device.submit(std::move(commands))).wait());
    const auto actual = require(output.download());
    for (unsigned i = 0; i < tags.size(); ++i) {
        const auto tag = tags[i];
        check(actual[i] == uint4{tag == 3u   ? 30u
                                 : tag == 9u ? 90u
                                             : 100u,
                                 1u, tag == 3u ? 3u : 7u,
                                 11u + (tag == 3u   ? 30u
                                        : tag == 9u ? 90u
                                                    : 100u)},
              "typed dispatch changed selection, side effects or fallback");
    }
}
void registered_execution(Device &device) {
    const std::array tags{3u, 9u, 17u, 0xffffffffu, 3u};
    const auto input = require(device.create_buffer<unsigned>(tags));
    auto output = device.create_buffer<uint4>(tags.size());
    const std::array selected_tags{3u};
    const DispatchCandidates registry{selected_tags};
    Kernel1D kernel = [registry](BufferRead<unsigned> in, BufferWrite<uint4> out) {
        const auto i = dispatch_id().x, tag = in.read(i);
        Var<unsigned> effects = 0u;
        const auto value = dispatch(
            tag, registry, [&] { effects.store(effects.load() + 1u); return def(100u); },
            dispatch_case(3u, [&] { effects.store(effects.load() + 1u); return def(30u); }),
            dispatch_case(9u, []() -> UInt { throw std::runtime_error("absent candidate executed on host"); }));
        auto callback = [](unsigned v) { return [v] { return def(v); }; };
        const std::array cases{dispatch_case(3u, callback(30u)), dispatch_case(9u, callback(90u))};
        const auto ranged = dispatch(tag, registry, [] { return def(100u); }, std::span{cases});
        const DispatchCandidates empty{std::span<const unsigned>{}};
        const auto fallback = dispatch(tag, empty, [] { return def(7u); }, dispatch_case(3u, callback(0u)));
        out.write(i, make_uint4(value, effects.load(), ranged, fallback));
    };
    for (const bool optimized : {false, true}) {
        auto shader = require(device.compile(kernel, {.optimize_ir = optimized}));
        CommandEncoder commands;
        require(commands.dispatch(shader(input, output), unsigned(tags.size()), 1u));
        require(require(device.submit(std::move(commands))).wait());
        const auto actual = require(output.download());
        for (unsigned i = 0; i < tags.size(); ++i) {
            const auto value = tags[i] == 3u ? 30u : 100u;
            check(actual[i] == uint4{value, 1u, value, 7u},
                  "registered dispatch changed single/default/empty selection or side effects");
        }
    }
}
} // namespace
int main(int argc, char **argv) {
    try {
        contracts();
        auto device = tests::create_device(argc > 1 ? argv[1] : "");
        if (!device) {
            std::cerr << device.error().describe() << '\n';
            return device.error().code == ErrorCode::backend_unavailable ? 77 : 1;
        }
        execution(*device);
        registered_execution(*device);
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
