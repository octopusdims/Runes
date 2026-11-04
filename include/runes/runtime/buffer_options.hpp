#pragma once
#include <cstddef>
#include <cstdint>

namespace runes {
enum class BufferUsage : std::uint8_t { ordinary, acceleration_build_input };
enum class BufferInitialization : std::uint8_t { zero, uninitialized };
// Immutability controls writes. Retaining contents for compilation is a
// separate policy; opaque storage never keeps a host fact mirror.
enum class ImmutableBufferPolicy : std::uint8_t { bounded_facts, opaque };
inline constexpr std::size_t immutable_buffer_fact_limit = 64 * 1024;

} // namespace runes
