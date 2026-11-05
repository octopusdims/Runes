#include <runes/ir.hpp>
#include "core/program_encoding.hpp"
#include "core/program_dump.hpp"

#include <bit>
#include <functional>
#include <iomanip>
#include <sstream>
#include <stdexcept>

namespace runes::ir {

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

std::string dump(const Function &f) { return runes::detail::dump_program(f); }

std::uint64_t stable_hash(const Function &f) {
    std::uint64_t hash = 14695981039346656037ull;
    runes::detail::encode_semantics(f, [&](std::uint8_t value) {
        hash ^= value;
        hash *= 1099511628211ull;
    });
    return hash;
}

} // namespace runes::ir
