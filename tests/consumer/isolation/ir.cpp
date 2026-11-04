#include <runes/ir.hpp>
int main() {
    runes::ir::Function function;
    function.blocks.push_back({.id = 0});
    auto two_dimensional = function;
    two_dimensional.dimensions = 2;
    return !runes::ir::validate(function) || runes::ir::dump(function).empty() ||
           runes::ir::stable_hash(function) == runes::ir::stable_hash(two_dimensional);
}
