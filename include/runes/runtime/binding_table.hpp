#pragma once

#include <cstddef>
#include <stdexcept>
#include <unordered_map>
#include <runes/runtime/pipeline.hpp>

namespace runes {

// Indexed resource banks can be assembled independently of the kernel's
// capture order. Repeated handles and absent slots affect the recorded graph.
class BindingTable {
    template <typename> friend class UnboundShader;
    struct Slot {
        ParameterKind kind;
        std::shared_ptr<rhi::ResourceState> resource;
    };
    std::vector<Slot> _slots;
    std::unordered_map<const rhi::ResourceState *, std::size_t> _first;
    std::vector<std::size_t> _layout;

    void append(ParameterKind kind, std::shared_ptr<rhi::ResourceState> resource) {
        const auto first = resource ? _first.try_emplace(resource.get(), _slots.size()).first->second : missing;
        _slots.push_back({kind, std::move(resource)});
        _layout.push_back(first);
    }

  public:
    static constexpr std::size_t missing = static_cast<std::size_t>(-1);

    void add(std::nullptr_t) { append(ParameterKind::buffer, nullptr); }
    template <typename Resource>
        requires requires(const Resource &resource) { { resource.binding() } -> std::same_as<rhi::ResourceBinding>; }
    void add(const Resource &resource) {
        auto binding = resource.binding();
        switch (binding.kind) {
        case ParameterKind::buffer:
        case ParameterKind::uniform: return append(binding.kind, std::move(binding.buffer));
        case ParameterKind::texture: return append(binding.kind, std::move(binding.texture));
        case ParameterKind::sampler: return append(binding.kind, std::move(binding.sampler));
        case ParameterKind::acceleration_structure: return append(binding.kind, std::move(binding.acceleration_structure));
        case ParameterKind::value: throw std::invalid_argument{"binding tables contain resources only"};
        }
    }

    [[nodiscard]] std::vector<std::size_t> layout() const { return _layout; }
};

// Hold compiled code and a capture-to-slot mapping. Only the table and the
// shaders returned from bind() retain allocations.
template <typename Shader> class UnboundShader {
    Shader _shader;
    std::vector<std::size_t> _layout;
    std::vector<std::size_t> _indices;

  public:
    UnboundShader(const BindingTable &table, Shader shader) : _shader{std::move(shader)}, _layout{table.layout()} {
        const auto &pipeline = _shader._impl;
        if (!pipeline) throw std::invalid_argument{"cannot detach an empty shader"};
        if (pipeline->immutable_bindings && !pipeline->immutable_bindings->empty())
            throw std::invalid_argument{"cannot detach specialized captures, compile with .immutable_fact_bytes = 0"};
        _indices.reserve(_shader._captures.size());
        for (auto &capture : _shader._captures) {
            auto it = table._first.find(capture.resource.get());
            if (it == table._first.end() || table._slots[it->second].kind != capture.descriptor.kind)
                throw std::invalid_argument{"shader capture is missing from the binding table"};
            _indices.push_back(it->second);
            capture.resource.reset();
        }
    }

    [[nodiscard]] Shader bind(const BindingTable &table) const {
        if (_layout != table._layout)
            throw std::invalid_argument{"binding table changed its slot count, missing resources or aliases"};
        auto shader = _shader;
        for (std::size_t i = 0; i < _indices.size(); ++i) {
            const auto &slot = table._slots[_indices[i]];
            auto &capture = shader._captures[i];
            if (slot.kind != capture.descriptor.kind)
                throw std::invalid_argument{"binding table resource kind does not match the shader"};
            capture.resource = slot.resource;
        }
        const auto &parameters = shader._impl->function->parameters;
        if (auto valid = detail::validate_captures(shader._captures, parameters,
                                                   parameters.size() - shader._captures.size(),
                                                   shader._impl->device_id);
            !valid)
            throw std::invalid_argument{valid.error().describe()};
        return shader;
    }
};

} // namespace runes
