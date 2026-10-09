#include "resource.hpp"
#include "compiler.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
namespace runes::cpu::internal {
void sample_level(Invocation *call, unsigned texture, unsigned sampler, float input_u, float input_v, float lod,
                  float *result) noexcept {
    if (lod != 0.0f) {
        *call->status = 4;
        return;
    }
#ifndef NDEBUG
    if (!std::isfinite(input_u) || !std::isfinite(input_v)) {
        *call->status = 2;
        return;
    }
#endif
    const auto width = call->counts[texture], height = call->strides[texture];
    const bool repeat_u = (call->strides[sampler] & 1u) != 0;
    const bool repeat_v = (call->strides[sampler] & 2u) != 0;
    auto address = [](float x, bool repeat) { return repeat ? x - std::floor(x) : std::clamp(x, 0.0f, 1.0f); };
    auto index = [](std::int64_t i, std::uint64_t extent, bool repeat) {
        const auto n = static_cast<std::int64_t>(extent);
        return repeat ? (i % n + n) % n : std::clamp(i, std::int64_t{0}, n - 1);
    };
    auto load = [&](std::int64_t x, std::int64_t y, unsigned lane) {
        const auto offset = (index(y, height, repeat_v) * width + index(x, width, repeat_u)) * 4 + lane;
        float value;
        std::memcpy(&value, static_cast<std::byte *>(call->buffers[texture]) + offset * sizeof(float), sizeof(float));
        return value;
    };
    const double u = address(input_u, repeat_u), v = address(input_v, repeat_v);
    if (call->counts[sampler] == 0) {
        for (unsigned c = 0; c < 4; ++c)
            result[c] = load(static_cast<std::int64_t>(u * width), static_cast<std::int64_t>(v * height), c);
    } else {
        const auto fx = u * width - 0.5, fy = v * height - 0.5;
        const auto x = static_cast<std::int64_t>(std::floor(fx)), y = static_cast<std::int64_t>(std::floor(fy));
        const auto tx = static_cast<float>(fx - x), ty = static_cast<float>(fy - y);
        for (unsigned c = 0; c < 4; ++c)
            result[c] = std::lerp(std::lerp(load(x, y, c), load(x + 1, y, c), tx),
                                  std::lerp(load(x, y + 1, c), load(x + 1, y + 1, c), tx), ty);
    }
}
std::span<std::byte> storage(detail::BufferState &state) {
    auto *buffer = dynamic_cast<Buffer *>(&state);
    if (!buffer) throw std::invalid_argument("resource is not a CPU buffer");
    return buffer->bytes;
}
std::span<std::byte> storage(detail::TextureState &state) {
    auto *texture = dynamic_cast<Texture *>(&state);
    if (!texture) throw std::invalid_argument("resource is not a CPU texture");
    return texture->bytes;
}

} // namespace runes::cpu::internal
