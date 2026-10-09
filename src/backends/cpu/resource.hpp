#pragma once
#include <runes/runtime/rhi/resource.hpp>
namespace runes::cpu::internal {
struct Buffer final : detail::BufferState {
    std::vector<std::byte> bytes;
    explicit Buffer(std::size_t size) : bytes(size) {}
};
struct Texture final : detail::TextureState {
    std::vector<std::byte> bytes;
    explicit Texture(std::size_t size) : bytes(size) {}
};
std::span<std::byte> storage(detail::BufferState &);
std::span<std::byte> storage(detail::TextureState &);

} // namespace runes::cpu::internal
