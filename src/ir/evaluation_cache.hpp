#pragma once

#include <utility>
#include <vector>
#include <runes/ir.hpp>

namespace runes::ir::detail {

// Cache only within one expression evaluation. Separate statement operands,
// loop iterations and dispatches must evaluate mutable reads again.
template<typename T>
class EvaluationCache {
    struct Entry {
        NodeId id;
        T value;
    };
    std::vector<Entry> _values;
    std::vector<std::size_t> _indices;
    unsigned _depth{0};

public:
    template<typename Evaluate>
    T evaluate(NodeId id, Evaluate &&evaluate_node, bool shared = true) {
        if (_depth == 0) { _values.clear(); }
        ++_depth;
        struct Scope {
            unsigned &depth;
            ~Scope() { --depth; }
        } scope{_depth};
        // Root results go straight to the caller. Keep the scope even for
        // single-use nodes so their children still share one evaluation.
        if (_depth == 1 || !shared) return std::forward<Evaluate>(evaluate_node)();
        if (id < _indices.size()) {
            const auto index = _indices[id];
            // Indices from earlier expressions are harmless: an entry must be
            // present in this evaluation and belong to the requested node.
            if (index < _values.size() && _values[index].id == id) {
                return _values[index].value;
            }
        }
        auto result = std::forward<Evaluate>(evaluate_node)();
        if (id >= _indices.size()) { _indices.resize(static_cast<std::size_t>(id) + 1u); }
        _indices[id] = _values.size();
        _values.push_back({id, result});
        return result;
    }
};

} // namespace runes::ir::detail
