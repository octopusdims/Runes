#include "presenter.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
namespace runes::window_detail {
void resize_rgba8(std::span<const std::uint8_t> input, WindowSize source, std::size_t stride, WindowSize destination,
                  std::vector<std::uint8_t> &output) {
    const auto count = std::uint64_t(destination.width) * destination.height;
    if (count > std::numeric_limits<std::size_t>::max() / 4) throw std::invalid_argument("software frame too large");
    output.resize(static_cast<std::size_t>(count) * 4);
    if (source == destination) {
        for (unsigned y = 0; y < source.height; ++y)
            std::memcpy(output.data() + std::size_t(y) * source.width * 4, input.data() + std::size_t(y) * stride,
                        std::size_t(source.width) * 4);
        for (std::size_t i = 3; i < output.size(); i += 4) output[i] = 255;
        return;
    }
    struct Horizontal {
        unsigned a, b;
        float weight;
    };
    std::vector<Horizontal> horizontal(destination.width);
    for (unsigned x = 0; x < destination.width; ++x) {
        const auto u =
            std::clamp((double(x) + .5) * source.width / destination.width - .5, 0., double(source.width - 1));
        const auto a = static_cast<unsigned>(u);
        horizontal[x] = {a, std::min(a + 1, source.width - 1), static_cast<float>(u - a)};
    }
    for (unsigned y = 0; y < destination.height; ++y) {
        const auto v =
            std::clamp((double(y) + .5) * source.height / destination.height - .5, 0., double(source.height - 1));
        const auto a = static_cast<unsigned>(v), b = std::min(a + 1, source.height - 1);
        const auto weight = static_cast<float>(v - a);
        const auto *top = input.data() + std::size_t(a) * stride, *bottom = input.data() + std::size_t(b) * stride;
        for (unsigned x = 0; x < destination.width; ++x) {
            const auto h = horizontal[x];
            auto *pixel = output.data() + (std::size_t(y) * destination.width + x) * 4;
            for (unsigned c = 0; c < 3; ++c)
                pixel[c] = static_cast<std::uint8_t>(
                    std::lerp(std::lerp(float(top[h.a * 4 + c]), float(top[h.b * 4 + c]), h.weight),
                              std::lerp(float(bottom[h.a * 4 + c]), float(bottom[h.b * 4 + c]), h.weight), weight) +
                    .5f);
            pixel[3] = 255;
        }
    }
}

} // namespace runes::window_detail
