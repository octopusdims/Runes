#pragma once
#include <runes/runtime/rhi/resource.hpp>
namespace runes::cpu::internal {
struct Buffer final : rhi::BufferState {
    std::vector<std::byte> bytes;
    explicit Buffer(std::size_t size) : bytes(size) {}
};
struct Texture final : rhi::TextureState {
    std::vector<std::byte> bytes;
    explicit Texture(std::size_t size) : bytes(size) {}
};
std::span<std::byte> storage(rhi::BufferState &);
std::span<std::byte> storage(rhi::TextureState &);

} // namespace runes::cpu::internal
