#include <runes/compiler.hpp>
int main() {
    auto f = std::make_shared<runes::ir::Function>();
    f->blocks.push_back({.id = 0});
    auto result = runes::compiler::prepare_entry({std::shared_ptr<const runes::ir::Function>{f}});
    return !result;
}
