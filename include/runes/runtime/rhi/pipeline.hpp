#pragma once

#include <compare>
#include <cstdint>
#include <memory>
#include <string>

#include <runes/ir.hpp>
#include <runes/codegen/binding_layout.hpp>
#include <runes/runtime/rhi/device_info.hpp>

namespace runes {

struct DispatchSize {
    std::uint32_t x{1};
    std::uint32_t y{1};
    std::uint32_t z{1};

    [[nodiscard]] static constexpr DispatchSize one(std::uint32_t x) noexcept {
        return {x, 1u, 1u};
    }
    [[nodiscard]] static constexpr DispatchSize two(std::uint32_t x,
                                                    std::uint32_t y) noexcept {
        return {x, y, 1u};
    }
    [[nodiscard]] static constexpr DispatchSize three(std::uint32_t x,
                                                      std::uint32_t y,
                                                      std::uint32_t z) noexcept {
        return {x, y, z};
    }
    [[nodiscard]] constexpr std::uint64_t volume() const noexcept {
        return static_cast<std::uint64_t>(x) * y * z;
    }
};

using ThreadgroupSize = DispatchSize;

struct CompileOptions {
    bool fast_math{false};
    [[nodiscard]] constexpr auto operator<=>(const CompileOptions &) const = default;
};

namespace detail {

struct PipelineImpl {
    std::shared_ptr<DeviceImpl> owner;
    DeviceId device_id{0};
    BackendKind backend{BackendKind::interpreter};
    std::shared_ptr<const ir::Function> function;
    std::string generated_source;
    codegen::BindingLayout binding_layout;
    virtual ~PipelineImpl() = default;
};

} // namespace detail

} // namespace runes
