#include <runes/ast/builder.hpp>
#include <runes/ir/translators/ast_to_ir.hpp>

int main() {
    auto source = std::make_shared<runes::ast::Function>();
    runes::ast::FunctionBuilder builder{source};
    auto description = runes::ir::describe_entry(source);
    auto lowered = runes::ir::lower_entry(source);
    return !description || !lowered || !description->function->blocks.empty() ||
           !runes::ir::validate(*lowered->function);
}
