#include <runes/ast/function.hpp>
#include "core/program_dump.hpp"
#include <unordered_set>
namespace runes::ast {
std::string dump(const Function &function) {
    std::string result;
    std::unordered_set<const Function *> seen;
    const auto visit = [&](auto &&self, const Function &f) -> void {
        if (!seen.insert(&f).second) return;
        result += f.callable ? "callable " : "entry ";
        result += runes::detail::dump_program(f);
        if (!f.tiles.nodes.empty()) result += f.tiles.dump();
        for (const auto &call : f.calls)
            if (call.callee) self(self, *call.callee);
    };
    visit(visit, function);
    return result;
}
} // namespace runes::ast
