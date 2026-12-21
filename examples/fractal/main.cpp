#include "fractal/fractal.hpp"
#include <runes/backends/interpreter.hpp>
#ifdef RUNES_EXAMPLE_CPU
#include <runes/backends/cpu.hpp>
#endif
#ifdef RUNES_EXAMPLE_VULKAN
#include <runes/backends/vulkan.hpp>
#endif
#ifdef RUNES_EXAMPLE_METAL
#include <runes/backends/metal.hpp>
#endif
#include <charconv>
#include <cstdlib>
#include <iostream>
#include <string_view>

using namespace runes;
using namespace runes::examples::fractal;

namespace {
Options parse_options(int argc, char **argv) {
    Options result;
    result.validation = std::getenv("RUNES_VULKAN_VALIDATION") != nullptr;
#ifdef RUNES_EXAMPLE_METAL
    result.backend = "metal";
#elif defined(RUNES_EXAMPLE_VULKAN)
    result.backend = "vulkan";
#elif defined(RUNES_EXAMPLE_CPU)
    result.backend = "cpu";
#else
    result.backend = "interpreter";
#endif
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg = argv[i];
        if (arg == "--help") {
            result.help = true;
            continue;
        }
        if (arg == "--benchmark") {
            result.benchmark = true;
            continue;
        }
        if (arg == "--validation") { result.validation = true; continue; }
        if (arg == "--vsync") {
            result.vsync = true;
            continue;
        }
        if (arg == "--uncapped") {
            result.vsync = false;
            continue;
        }
        if (i + 1 == argc) {
            throw std::runtime_error{"missing value for " + std::string{arg}};
        }
        const std::string_view value = argv[++i];
        if (arg == "--backend") {
            result.backend = value;
            continue;
        }
        std::uint32_t number{};
        auto parsed = std::from_chars(value.data(), value.data() + value.size(), number);
        if (parsed.ec != std::errc{} || parsed.ptr != value.data() + value.size()) {
            throw std::runtime_error{"invalid integer for " + std::string{arg}};
        }
        if (arg == "--width") {
            result.width = number;
        } else if (arg == "--height") {
            result.height = number;
        } else if (arg == "--iterations") {
            result.iterations = number;
        } else if (arg == "--frames") {
            result.frames = number;
        } else if (arg == "--warmup") {
            result.warmup = number;
        } else {
            throw std::runtime_error{"unknown option: " + std::string{arg}};
        }
    }
    if (result.width < 16 || result.width > 4096 || result.height < 16 || result.height > 4096 ||
        result.iterations < 1 || result.iterations > 4096 || result.frames > 10000 || result.warmup > 1000) {
        throw std::runtime_error{
            "width/height: 16..4096; iterations: 1..4096; frames: 0..10000; warmup: 0..1000"};
    }
    if (result.benchmark && result.frames == 0) {
        result.frames = 120;
    }
    return result;
}
} // namespace

int main(int argc, char **argv) {
    try {
        const auto options = parse_options(argc, argv);
        if (options.help) {
            std::cout << "Runes Mandelbrot (backend-independent compute)\n"
                         "  --backend NAME        vulkan, metal, cpu or interpreter (Interpreter is headless only)\n"
                         "  --width N --height N   Window points, or benchmark pixels (default 960x640)\n"
                         "  --iterations N        Maximum iterations, 1..4096 (default 256)\n"
                         "  --benchmark           Headless, no VSync; prints GPU/wall median and P95\n"
                         "  --validation          Enable the Vulkan validation layer\n"
                         "  --frames N            Measured frames; default unlimited window / 120 benchmark\n"
                         "  --warmup N            Warmup frames (default 10)\n"
                         "  --uncapped            Disable VSync and frame-rate pacing (default)\n"
                         "  --vsync               Enable display synchronization; V toggles it live\n"
                         "Animation starts automatically and loops. Drag / scroll: manual pan / zoom.\n"
                         "+ / -: iterations. [ / ]: resolution. V: VSync. Space: pause / resume tour. R: "
                         "restart. Esc: close.\n";

            return 0;
        }
        Context context;
        require(context.register_backend(
            "interpreter", [] { return std::expected<Device, Error>{interpreter::create_device()}; }));
#ifdef RUNES_EXAMPLE_CPU
        require(context.register_backend("cpu", [] { return cpu::create_device(); }));
#endif
#ifdef RUNES_EXAMPLE_METAL
        require(context.register_backend("metal", [] { return metal::create_device(); }));
#endif
#ifdef RUNES_EXAMPLE_VULKAN
        require(context.register_backend("vulkan", [validation = options.validation] { return vulkan::create_device({.validation = validation}); }));
#endif
        auto device = context.create_device(options.backend);
        if (!device) {
            std::cerr << device.error().describe() << '\n';
            return 77;
        }
        if (!options.benchmark && !device->capabilities().presentation) {
            throw std::runtime_error{"selected backend has no presentation support; use --benchmark"};
        }
        auto renderer = std::make_unique<Renderer>(std::move(*device), options);
        if (options.benchmark) {
            return benchmark(*renderer, options);
        }
#ifdef RUNES_EXAMPLE_WINDOW
        return run_window(std::move(renderer), options);
#else
        throw std::runtime_error{
            "window support was not built; use --benchmark or enable RUNES_BUILD_WINDOW_EXAMPLE"};
#endif
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
