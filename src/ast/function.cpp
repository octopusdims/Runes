#include <runes/ast/function.hpp>
#include <stdexcept>

namespace runes::ast {
const Node &Function::node(NodeId id) const {
    if (id >= nodes.size()) {
        throw std::out_of_range{"invalid Runes node id"};
    }
    return nodes[id];
}

Node &Function::node(NodeId id) {
    if (id >= nodes.size()) {
        throw std::out_of_range{"invalid Runes node id"};
    }
    return nodes[id];
}

const Block &Function::block(BlockId id) const {
    if (id >= blocks.size()) {
        throw std::out_of_range{"invalid Runes block id"};
    }
    return blocks[id];
}

Block &Function::block(BlockId id) {
    if (id >= blocks.size()) {
        throw std::out_of_range{"invalid Runes block id"};
    }
    return blocks[id];
}

} // namespace runes::ast
