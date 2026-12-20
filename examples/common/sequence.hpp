#pragma once

#include "example_helpers.hpp"

#include <charconv>
#include <cmath>
#include <filesystem>

namespace runes::examples {

inline unsigned parse_uint_arg(int argc, char **argv, std::string_view flag,
                               unsigned fallback, unsigned max_value = 2000u) {
    const auto text = parse_value_arg(argc, argv, flag);
    if (!text) return fallback;
    unsigned value = 0;
    const auto [end, ec] = std::from_chars(text->data(), text->data() + text->size(), value);
    check(ec == std::errc{} && end == text->data() + text->size() && value > 0 && value <= max_value,
          "expected positive integer");
    return value;
}

struct FrameSequence {
    const std::filesystem::path path;
    unsigned count = 0;
    unsigned width, height;

    FrameSequence(int argc, char **argv, std::string_view fallback)
        : path{parse_value_arg(argc, argv, "--out").value_or(fallback)} {
        count = parse_uint_arg(argc, argv, "--frames", 1u, 1000u);
        width = parse_uint_arg(argc, argv, "--width", count == 1 ? 1600u : 1152u, 8192u);
        height = parse_uint_arg(argc, argv, "--height", count == 1 ? 1000u : 720u, 8192u);
    }

    float phase(unsigned i) const { return float(i) / float(count); }

    void save(unsigned i, std::span<const float4> pixels) const {
        for (const auto &p : pixels)
            for (unsigned c = 0; c < 3; ++c) check(std::isfinite(p[c]), "invalid color");
        const auto file = count == 1 ? path : path.parent_path() /
            (path.stem().string() + "-" + std::to_string(i) + ".ppm");
        write_ppm(file.string(), width, height, pixels);
    }
};

// One pipeline per sequence. Only the ordinary value arguments change between dispatches.
template<class Bind>
void render_sequence(Device &device, int argc, char **argv, std::string_view fallback, Bind bind) {
    const FrameSequence frames{argc, argv, fallback};
    auto output = device.create_buffer<float4>(frames.width * frames.height);
    for (unsigned i = 0; i < frames.count; ++i) {
        CommandEncoder commands;
        require(commands.dispatch(bind(output, frames.phase(i)), DispatchSize::two(frames.width, frames.height)));
        require(require(device.submit(std::move(commands))).wait());
        frames.save(i, require(output.download()));
    }
}

} // namespace runes::examples
