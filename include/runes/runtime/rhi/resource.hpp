#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <source_location>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include <runes/dsl/detail/function_builder.hpp>
#include <runes/ir.hpp>
#include <runes/runtime/rhi/device_info.hpp>

namespace runes {

enum class BufferUsage : std::uint8_t { ordinary, acceleration_build_input };

namespace detail {

inline void reject_host_access_during_recording(
    std::string_view resource,
    const std::source_location &where = std::source_location::current()) {
    if (dsl::detail::FunctionBuilder::try_current() != nullptr) {
        throw dsl::detail::BuildFailure{Error{
            .code = ErrorCode::invalid_binding,
            .message = "host " + std::string{resource} +
                       " access is unavailable during DSL recording; use resource-> for device operations",
            .location = SourceLocation::current(where),
        }};
    }
}

struct ResourceState {
    std::shared_ptr<DeviceImpl> owner;
    DeviceId device_id{0};
    mutable std::mutex mutex;
    virtual ~ResourceState() = default;
    [[nodiscard]] virtual void *native_handle() const noexcept { return nullptr; }
};

struct BufferDesc {
    ir::Type type{};
    std::size_t element_size{0};
    std::size_t count{0};
    BufferUsage usage{BufferUsage::ordinary};
};

enum class TextureFormat : std::uint8_t { rgba32float, depth32float };

struct TextureDesc {
    std::uint32_t width{0};
    std::uint32_t height{0};
    TextureFormat format{TextureFormat::rgba32float};
};

struct BufferState : ResourceState {
    ir::Type type{};
    std::size_t element_size{0};
    std::size_t count{0};
    BufferUsage usage{BufferUsage::ordinary};
    [[nodiscard]] std::size_t size_bytes() const noexcept { return element_size * count; }
    // Only host backends expose storage here. GPU storage lives in the backend subclass.
    [[nodiscard]] virtual std::span<std::byte> host_bytes() noexcept { return {}; }
};

struct TextureState : ResourceState {
    ir::Type type{};
    std::uint32_t width{0};
    std::uint32_t height{0};
    TextureFormat format{TextureFormat::rgba32float};
    [[nodiscard]] std::size_t size_bytes() const noexcept {
        return static_cast<std::size_t>(width) * height *
               (format == TextureFormat::rgba32float ? sizeof(float4) : sizeof(float));
    }
    [[nodiscard]] virtual std::span<std::byte> host_bytes() noexcept { return {}; }
};

enum class Filter : std::uint8_t { nearest, linear };
enum class AddressMode : std::uint8_t { clamp_to_edge, repeat };

struct SamplerState : ResourceState {
    Filter filter{Filter::nearest};
    AddressMode address_u{AddressMode::clamp_to_edge};
    AddressMode address_v{AddressMode::clamp_to_edge};
};

struct AccelerationStructureState : ResourceState {
    enum class Kind : std::uint8_t { triangles, instances };
    Kind kind{Kind::triangles};
    // Immutable instance structures retain every referenced triangle structure.
    std::vector<std::shared_ptr<AccelerationStructureState>> children;
};

struct ResourceBinding {
    ir::ParameterKind kind{ir::ParameterKind::buffer};
    std::shared_ptr<BufferState> buffer;
    std::shared_ptr<TextureState> texture;
    std::shared_ptr<SamplerState> sampler;
    std::shared_ptr<AccelerationStructureState> acceleration_structure;
};

// Synchronous convenience transfers are submitted to the owning device's default stream.
[[nodiscard]] std::expected<void, Error> upload_buffer(
    const std::shared_ptr<BufferState> &, std::span<const std::byte>, std::size_t offset = 0);
[[nodiscard]] std::expected<std::vector<std::byte>, Error> download_buffer(
    const std::shared_ptr<BufferState> &, std::size_t offset, std::size_t size);
[[nodiscard]] std::expected<void, Error> upload_texture(
    const std::shared_ptr<TextureState> &, std::span<const std::byte>);
[[nodiscard]] std::expected<std::vector<std::byte>, Error> download_texture(
    const std::shared_ptr<TextureState> &);

} // namespace detail

} // namespace runes
