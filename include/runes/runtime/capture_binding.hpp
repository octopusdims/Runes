#pragma once
#include <memory>
#include <runes/core/program.hpp>

namespace runes::detail {
struct ResourceState;
}
namespace runes {
struct CaptureBinding {
    std::shared_ptr<detail::ResourceState> resource;
    Parameter descriptor;
    std::uint64_t device_id{};
    std::uint32_t parameter_index{};
};
} // namespace runes
