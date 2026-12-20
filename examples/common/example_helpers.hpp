#pragma once

#include <runes/backends/interpreter.hpp>
#include <runes/runtime/context.hpp>
#ifdef RUNES_EXAMPLE_CPU
#include <runes/backends/cpu.hpp>
#endif
#ifdef RUNES_EXAMPLE_METAL
#include <runes/backends/metal.hpp>
#endif
#ifdef RUNES_EXAMPLE_VULKAN
#include <runes/backends/vulkan.hpp>
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <expected>
#include <fstream>
#include <iostream>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace runes::examples {

// Exit code 77 signals CTest to mark an example as skipped when a requested
// GPU or optional backend is unavailable on the current machine.
struct BackendUnavailable final : std::runtime_error {
    using std::runtime_error::runtime_error;
};

template <typename T> [[nodiscard]] T require(std::expected<T, Error> result) {
    if (!result) {
        throw std::runtime_error{result.error().describe()};
    }
    if constexpr (!std::is_void_v<T>) {
        return std::move(*result);
    }
}

inline void require(std::expected<void, Error> result) {
    if (!result) {
        throw std::runtime_error{result.error().describe()};
    }
}

inline void check(bool condition, const char *message) {
    if (!condition) {
        throw std::runtime_error{message};
    }
}

inline void check_near(float actual, float expected, float tolerance, const char *label) {
    if (!std::isfinite(actual) || std::abs(actual - expected) > tolerance) {
        throw std::runtime_error{std::string{label} + ": expected " + std::to_string(expected) +
                                 ", got " + std::to_string(actual)};
    }
}

inline void register_backends(Context &context, bool include_interpreter = true) {
    if (include_interpreter) {
        require(context.register_backend("interpreter", [] {
            return std::expected<Device, Error>{interpreter::create_device()};
        }));
    }
#ifdef RUNES_EXAMPLE_CPU
    require(context.register_backend("cpu", [] { return cpu::create_device(); }));
#endif
#ifdef RUNES_EXAMPLE_METAL
    require(context.register_backend("metal", [] { return metal::create_device(); }));
#endif
#ifdef RUNES_EXAMPLE_VULKAN
    require(context.register_backend("vulkan", [] { return vulkan::create_device(); }));
#endif
}

[[nodiscard]] inline std::string_view default_compute_backend() noexcept {
#ifdef RUNES_EXAMPLE_METAL
    return "metal";
#elif defined(RUNES_EXAMPLE_VULKAN)
    return "vulkan";
#elif defined(RUNES_EXAMPLE_CPU)
    return "cpu";
#else
    return "interpreter";
#endif
}

[[nodiscard]] inline std::string_view default_graphics_backend() noexcept {
#ifdef RUNES_EXAMPLE_METAL
    return "metal";
#elif defined(RUNES_EXAMPLE_VULKAN)
    return "vulkan";
#else
    return "vulkan";
#endif
}

// Accepts either `--backend <name>` or a bare positional backend name,
// skipping values belonging to other `--<opt> <value>` flags.
[[nodiscard]] inline std::string_view parse_backend_arg(int argc, char **argv,
                                                        std::string_view fallback) {
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::string_view{argv[i]} == "--backend") {
            return argv[i + 1];
        }
    }
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg = argv[i];
        if (arg == "--backend" || arg == "--out" || arg == "--count" || arg == "--frames" ||
            arg == "--width" || arg == "--height" || arg == "--steps" || arg == "--view" ||
            arg == "--grid" || arg == "--spp" || arg == "--debug") {
            ++i;
            continue;
        }
        if (!arg.starts_with('-')) {
            return arg;
        }
    }
    return fallback;
}

[[nodiscard]] inline bool has_flag(int argc, char **argv, std::string_view flag) noexcept {
    for (int i = 1; i < argc; ++i) {
        if (std::string_view{argv[i]} == flag) {
            return true;
        }
    }
    return false;
}

[[nodiscard]] inline std::optional<std::string_view> parse_value_arg(int argc, char **argv,
                                                                     std::string_view option) {
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::string_view{argv[i]} == option) {
            return std::string_view{argv[i + 1]};
        }
    }
    return std::nullopt;
}

[[nodiscard]] inline Device create_device_or_skip(std::string_view backend,
                                                  bool include_interpreter = true) {
    Context context;
    register_backends(context, include_interpreter);
    auto created = context.create_device(backend);
    if (!created) {
        if (created.error().code == ErrorCode::backend_unavailable) {
            throw BackendUnavailable{created.error().describe()};
        }
        throw std::runtime_error{created.error().describe()};
    }
    return std::move(*created);
}

inline void write_ppm(std::string_view path, std::uint32_t width, std::uint32_t height,
                      std::span<const float4> pixels) {
    check(pixels.size() == static_cast<std::size_t>(width) * height,
          "PPM pixel count does not match dimensions");
    std::ofstream out{std::string{path}, std::ios::binary};
    if (!out) {
        throw std::runtime_error{"cannot open output file: " + std::string{path}};
    }
    out << "P6\n" << width << ' ' << height << "\n255\n";
    for (const auto &pixel : pixels) {
        for (unsigned c = 0; c < 3; ++c) {
            const auto byte = static_cast<unsigned char>(
                std::clamp(pixel[c], 0.0f, 1.0f) * 255.0f + 0.5f);
            out.write(reinterpret_cast<const char *>(&byte), 1);
        }
    }
    if (!out) {
        throw std::runtime_error{"failed writing PPM image: " + std::string{path}};
    }
}

template <typename Fn> int run_example(Fn &&fn) {
    try {
        fn();
        return 0;
    } catch (const BackendUnavailable &skip) {
        std::cerr << "skip: " << skip.what() << '\n';
        return 77;
    } catch (const std::exception &error) {
        std::cerr << "error: " << error.what() << '\n';
        return 1;
    }
}

} // namespace runes::examples
