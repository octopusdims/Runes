#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include <runes/ir.hpp>

namespace runes::graphics {

struct VertexAttributeDesc {
    std::uint32_t location{0};
    ir::Type type{};
    std::size_t offset{0};
};

class VertexLayout {
private:
    std::size_t _stride{0};
    std::vector<VertexAttributeDesc> _attributes;

public:
    explicit VertexLayout(std::size_t stride) : _stride{stride} {}

    template<DslPrimitive T>
    VertexLayout &attribute(std::uint32_t location, std::size_t offset) {
        _attributes.push_back(VertexAttributeDesc{
            .location = location, .type = ir::type_of<T>(), .offset = offset});
        return *this;
    }

    [[nodiscard]] std::size_t stride() const noexcept { return _stride; }
    [[nodiscard]] std::span<const VertexAttributeDesc> attributes() const noexcept {
        return _attributes;
    }
};

} // namespace runes::graphics
