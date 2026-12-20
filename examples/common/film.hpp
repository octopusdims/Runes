#pragma once

#include "example_helpers.hpp"
#include <runes/debug.hpp>

#include <algorithm>
#include <charconv>
#include <cmath>
#include <filesystem>
#include <vector>

namespace runes::examples {

// Shared host I/O for progressive image examples (smallpt, nebula).
struct Film {
    unsigned width, height, spp, rows;
    std::string_view backend, output, directory;
    DebugOptions debug{};
    std::shared_ptr<DebugTrace> trace;
    Device device;

    Film(int argc, char **argv, unsigned w, unsigned h, unsigned samples)
        : width(w), height(h), spp(samples), backend(default_compute_backend()) {
        for (int i = 1; i < argc; i += 2) {
            check(i + 1 < argc, "missing option value");
            std::string_view option = argv[i], value = argv[i + 1];
            if (option == "--backend") backend = value;
            else if (option == "--out") output = value;
            else if (option == "--debug") directory = value;
            else {
                unsigned n{};
                auto [end, ec] = std::from_chars(value.data(), value.data() + value.size(), n);
                check(ec == std::errc{} && end == value.data() + value.size() && n, "expected positive integer");
                if (option == "--width") width = n;
                else if (option == "--height") height = n;
                else if (option == "--spp") spp = n;
                else throw std::runtime_error{"unknown option: " + std::string{option}};
            }
        }
        check(width <= 16384 && height <= 16384 && spp <= 1048576, "image or sample count too large");
        if (!directory.empty()) {
            check(backend == "interpreter", "use --backend interpreter for tracing");
            debug = {.ast = true, .ir_before = true, .ir_after = true,
                     .msl = debug_msl_available(), .spirv = debug_spirv_available(),
                     .trace_id = DispatchSize{width / 2, height / 2, 0}, .trace_limit = 32768};
            trace = debug.make_trace();
            device = interpreter::create_debug_device(trace);
        } else {
            device = create_device_or_skip(backend);
        }
        rows = trace ? height : std::max(1u, 8388608u / width / spp);
        std::cout << backend << " | " << width << " x " << height << " | " << spp << " spp\n";
    }

    auto compile(const auto &kernel) const {
        return require(compile_debug(device, kernel, directory, debug));
    }

    DispatchSize strip(unsigned row) const {
        return DispatchSize::two(width, std::min(rows, height - row));
    }

    void save(const Buffer<float3> &image, auto map) const {
        auto linear = require(image.download());
        std::vector<float4> pixels(linear.size());
        float peak = 0.f;
        for (std::size_t i = 0; i < linear.size(); ++i) {
            for (unsigned c = 0; c < 3; ++c) {
                float x = linear[i][c];
                check(std::isfinite(x) && x >= 0.f, "invalid radiance");
                peak = std::max(peak, x);
                pixels[i][c] = std::pow(map(x), 1.f / 2.2f);
            }
        }
        check(peak > 0.f, "empty render");
        if (!output.empty()) write_ppm(output, width, height, pixels);
        if (trace) {
            std::ofstream log;
            log.exceptions(std::ios::failbit | std::ios::badbit);
            log.open(std::filesystem::path{directory} / "trace.txt");
            log << trace->format();
            log.close();
        }
        std::cout << "Peak linear radiance: " << peak << '\n';
    }
};

} // namespace runes::examples
