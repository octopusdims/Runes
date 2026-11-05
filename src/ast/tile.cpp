#include <runes/ast/tile.hpp>
#include <sstream>

namespace runes::tile {
std::string Function::dump() const {
    static constexpr const char *names[]{"splat",     "arange", "unary", "binary", "intrinsic", "reshape",
                                         "transpose", "load",   "store", "sum",    "max",       "dot",
                                         "local",     "assign", "cast",  "select"};
    std::ostringstream out;
    for (std::size_t i = 0; i < nodes.size(); ++i) {
        const auto &n = nodes[i];
        if (n.result != ~0u) out << '%' << n.result << " = ";
        out << "tile." << names[static_cast<unsigned>(n.op)] << '<' << n.element_type.to_string() << ">[";
        for (auto extent : n.shape) out << extent << ',';
        out << "] blocked(" << n.detail << ")";
        for (auto operand : n.operands) out << " %" << operand;
        out << " @ " << n.location.file << ':' << n.location.line << '\n';
    }
    return out.str();
}
} // namespace runes::tile
